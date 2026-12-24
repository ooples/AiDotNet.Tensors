<#
.SYNOPSIS
  Packs AiDotNet.Native.CUDA from small dummy DLLs and checks that the packages rebuild them byte for byte.

.DESCRIPTION
  The release pipeline is otherwise the only place that runs tools/pack-cuda-split.ps1, so a change that breaks it
  (a stricter nuget.config, for example) would first show up as a failed release. This check:
    1. stages random dummy files under the real DLL names with tools/stage-cuda-redist.ps1 -LocalSource;
    2. runs tools/pack-cuda-split.ps1 with 1 MiB chunks, so several DLLs span more than one fragment package;
    3. checks that the meta package depends on every fragment, and that the chunks inside the packages join up to
       the original files;
    4. on Windows, builds and publishes a consumer project that references the meta package, and compares the DLLs
       in both output folders with the originals.

  Nothing is published. The version does not exist on nuget.org, so the fragments can only come from the pack output.
  The staged dummy files are removed afterwards; the check refuses to run when CUDA files are already staged.

.EXAMPLE
  pwsh ./tools/Test-CudaSplitPack.ps1
#>
param(
    [string]$Version = "9999.0.0-splitpack"
)

$ErrorActionPreference = "Stop"
$cudaDir = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "../src/AiDotNet.Native.CUDA"))
$nativeDir = Join-Path $cudaDir "runtimes/win-x64/native"
$generated = @(
    (Join-Path $cudaDir "NATIVE-MANIFEST.json"),
    (Join-Path $cudaDir "build/cuda-fragments.manifest"))

if (@(Get-ChildItem $nativeDir -Filter *.dll -ErrorAction SilentlyContinue).Count -gt 0) {
    throw "CUDA DLLs are already staged in $nativeDir; this check would replace them. Move them away first."
}
foreach ($file in $generated) {
    if (Test-Path -LiteralPath $file) { throw "$file already exists; this check would replace it. Move it away first." }
}

$scratch = Join-Path ([System.IO.Path]::GetTempPath()) "cuda-split-pack-$([Guid]::NewGuid().ToString('N'))"
$source = Join-Path $scratch "source"
$packages = Join-Path $scratch "out"
$joined = Join-Path $scratch "joined"
$consumer = Join-Path $scratch "consumer"
foreach ($dir in @($source, $packages, $joined, $consumer)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }

# Sizes in bytes: below, exactly at and above the 1 MiB chunk size.
$dummies = [ordered]@{
    "cudart64_12.dll"          = 4097
    "cublas64_12.dll"          = 1MB
    "cublasLt64_12.dll"        = 2MB + 12345
    "nvrtc64_120_0.dll"        = 1MB + 1
    "nvrtc-builtins64_126.dll" = 65536
}

function Assert-SameFiles([string]$folder, [string]$what) {
    foreach ($name in $dummies.Keys) {
        $actual = Join-Path $folder $name
        if (-not (Test-Path -LiteralPath $actual)) { throw "$what has no $name." }
        $want = (Get-FileHash -LiteralPath (Join-Path $source $name) -Algorithm SHA256).Hash
        $got = (Get-FileHash -LiteralPath $actual -Algorithm SHA256).Hash
        if ($want -ne $got) { throw "$what has a $name that differs from the original." }
    }
    Write-Host "$what matches the originals ($($dummies.Count) files)."
}

$previousPackages = $env:NUGET_PACKAGES
try {
    # A private packages folder, so neither a cached package can hide a restore failure nor a dummy can stay behind.
    $env:NUGET_PACKAGES = Join-Path $scratch "packages"

    foreach ($name in $dummies.Keys) {
        $bytes = [byte[]]::new($dummies[$name])
        [System.Random]::Shared.NextBytes($bytes)
        [System.IO.File]::WriteAllBytes((Join-Path $source $name), $bytes)
    }

    & (Join-Path $PSScriptRoot "stage-cuda-redist.ps1") -LocalSource $source -LocalSourceVersion "0.0.0-dummy"
    & (Join-Path $PSScriptRoot "pack-cuda-split.ps1") -Version $Version -OutDir $packages -ChunkMiB 1

    # The chunks inside the packages, joined in order, must be the original files.
    $fragments = @{}
    $dependencies = @()
    foreach ($package in Get-ChildItem $packages -Filter *.nupkg) {
        $zip = [System.IO.Compression.ZipFile]::OpenRead($package.FullName)
        try {
            foreach ($entry in $zip.Entries) {
                if ($entry.FullName -like "cuda-fragments/*") {
                    $target = Join-Path $scratch "chunk-$($entry.Name)"
                    [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target)
                    $fragments[$entry.Name] = $target
                }
                elseif ($entry.FullName -eq "AiDotNet.Native.CUDA.nuspec") {
                    $reader = [System.IO.StreamReader]::new($entry.Open())
                    try { $nuspec = [xml]$reader.ReadToEnd() } finally { $reader.Dispose() }
                    $dependencies = @($nuspec.GetElementsByTagName("dependency") | ForEach-Object { "$($_.id) $($_.version)" })
                }
            }
        }
        finally { $zip.Dispose() }
    }
    if ($fragments.Count -le $dummies.Count) { throw "Expected DLLs split over several fragments, found $($fragments.Count) chunk(s)." }
    foreach ($index in 1..$fragments.Count) {
        $expected = "AiDotNet.Native.CUDA.Fragments.$index $Version"
        if ($dependencies -notcontains $expected) { throw "The meta package does not depend on $expected." }
    }
    foreach ($name in $dummies.Keys) {
        $stream = [System.IO.File]::Create((Join-Path $joined $name))
        try {
            for ($i = 0; $fragments.ContainsKey(("{0}.{1:D3}" -f $name, $i)); $i++) {
                $chunk = [System.IO.File]::ReadAllBytes($fragments[("{0}.{1:D3}" -f $name, $i)])
                $stream.Write($chunk, 0, $chunk.Length)
            }
        }
        finally { $stream.Dispose() }
    }
    Assert-SameFiles $joined "The content of the $($fragments.Count) fragment packages"

    if ($IsWindows) {
        @"
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="nuget.org" value="https://api.nuget.org/v3/index.json" protocolVersion="3" />
    <add key="pack-output" value="$([System.Security.SecurityElement]::Escape($packages))" />
  </packageSources>
  <packageSourceMapping>
    <clear />
    <packageSource key="nuget.org"><package pattern="*" /></packageSource>
    <packageSource key="pack-output"><package pattern="AiDotNet.Native.CUDA*" /></packageSource>
  </packageSourceMapping>
</configuration>
"@ | Set-Content -LiteralPath (Join-Path $consumer "nuget.config") -Encoding UTF8
        @"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net10.0</TargetFramework>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="AiDotNet.Native.CUDA" Version="$Version" />
  </ItemGroup>
</Project>
"@ | Set-Content -LiteralPath (Join-Path $consumer "Consumer.csproj") -Encoding UTF8
        Set-Content -LiteralPath (Join-Path $consumer "Program.cs") -Value "return 0;" -Encoding UTF8
        $built = Join-Path $scratch "built"
        $published = Join-Path $scratch "published"
        & dotnet build (Join-Path $consumer "Consumer.csproj") -c Release -o $built --nologo -v minimal
        if ($LASTEXITCODE -ne 0) { throw "The consumer project does not build." }
        Assert-SameFiles $built "The consumer's build output"
        & dotnet publish (Join-Path $consumer "Consumer.csproj") -c Release -o $published --nologo -v minimal
        if ($LASTEXITCODE -ne 0) { throw "The consumer project does not publish." }
        Assert-SameFiles $published "The consumer's publish output"
    }
}
finally {
    $env:NUGET_PACKAGES = $previousPackages
    foreach ($name in $dummies.Keys) { Remove-Item -LiteralPath (Join-Path $nativeDir $name) -Force -ErrorAction SilentlyContinue }
    foreach ($file in $generated) { Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue }
    Remove-Item -LiteralPath (Join-Path $cudaDir "obj/cuda-split") -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $scratch -Recurse -Force -ErrorAction SilentlyContinue
}
Write-Host "CUDA split packaging check passed. Nothing was published."
