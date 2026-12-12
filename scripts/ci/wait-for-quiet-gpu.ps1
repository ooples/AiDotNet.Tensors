# Waits until no other process is loading the GPU this job is about to measure, up to -MaxWaitMinutes.
#
# The self-hosted CUDA runners share their card with research runs on the same machine. On 2026-11-13 another
# process held 13.5 to 19.5 GB of the RTX 3090's 24 GB at 100 % utilisation through a nightly run: the suites spilled
# into WDDM system-memory fallback and ran past the watchdog, and device-wide measurements (free memory, timings) read
# the other process's activity as ours. The runner's service account cannot list another user's GPU processes, so this
# judges by the device totals before the job starts any GPU work of its own: busy while memory in use exceeds
# -MaxBusyMemoryGb or the mean utilisation over a few samples reaches -MaxBusyUtilizationPercent.
#
# On timeout the job proceeds (a nightly run is better late and annotated than missing) with a warning naming what was
# seen, so a failure under load is attributable. Every wait is written to the job summary.
param(
    [int] $MaxWaitMinutes = 30,
    [double] $MaxBusyMemoryGb = 3,
    [int] $MaxBusyUtilizationPercent = 40,
    [string] $Label = 'GPU work'
)

# Seconds left before -Deadline, never negative.
function Get-RemainingSeconds([datetime] $Deadline) {
    [math]::Max(0, [math]::Ceiling(($Deadline - (Get-Date)).TotalSeconds))
}

# One reading of the device, its retries bounded by -Deadline: a backoff never sleeps past it, and a device still
# unreadable once the budget is spent fails explicitly instead of delaying the job that follows.
function Read-Gpu([datetime] $Deadline) {
    $samples = 1..3 | ForEach-Object {
        if ($_ -gt 1) { Start-Sleep -Seconds ([math]::Min(5, (Get-RemainingSeconds $Deadline))) }
        # NVSMI_GPU (set by the workflow's GPU step from the runner's CUDA_VISIBLE_DEVICES pin) selects this runner's
        # card on a multi-GPU machine; otherwise the first line is the only card.
        $select = if ($env:NVSMI_GPU) { @('-i', $env:NVSMI_GPU) } else { @() }
        # nvidia-smi can fail a single query while another process saturates the card (exit 255 at 23.4 GB and 100 %
        # on the RTX 3090, 2026-12-10), so one failed reading is retried; only a device that stays unreadable fails.
        $line = $null
        foreach ($attempt in 1..5) {
            $line = & nvidia-smi @select --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
            if ($LASTEXITCODE -eq 0 -and $line) { break }
            if ($attempt -eq 5) { throw "nvidia-smi failed ($LASTEXITCODE) on five consecutive attempts." }
            $remaining = Get-RemainingSeconds $Deadline
            if ($remaining -le 0) {
                throw "nvidia-smi failed ($LASTEXITCODE) on attempt $attempt and the wait budget is spent; no valid GPU reading."
            }
            # Write-Host, not Write-Output: inside this pipeline the message would become one of the samples.
            Write-Host "nvidia-smi failed ($LASTEXITCODE); retrying the reading."
            Start-Sleep -Seconds ([math]::Min(10 * $attempt, $remaining))
        }
        $parts = ($line | Select-Object -First 1).Split(',') | ForEach-Object { [double]$_.Trim() }
        [pscustomobject]@{ MemoryGb = $parts[0] / 1024; Utilization = $parts[1] }
    }
    [pscustomobject]@{
        MemoryGb = [math]::Round(($samples | Measure-Object MemoryGb -Maximum).Maximum, 1)
        Utilization = [math]::Round(($samples | Measure-Object Utilization -Average).Average)
    }
}

$start = Get-Date
$deadline = $start.AddMinutes($MaxWaitMinutes)
while ($true) {
    $gpu = Read-Gpu $deadline
    $busy = $gpu.MemoryGb -gt $MaxBusyMemoryGb -or $gpu.Utilization -ge $MaxBusyUtilizationPercent
    $waited = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
    if (-not $busy) {
        $msg = "GPU quiet before ${Label}: $($gpu.MemoryGb) GB in use, $($gpu.Utilization) % utilisation (waited $waited min)."
        Write-Output $msg
        $msg | Out-File -Append -FilePath $env:GITHUB_STEP_SUMMARY
        exit 0
    }
    if ((Get-Date) -ge $deadline) {
        $msg = "GPU still busy before ${Label} after $waited min: $($gpu.MemoryGb) GB in use, $($gpu.Utilization) % utilisation by other processes. Results below were measured under that load."
        Write-Output "::warning::$msg"
        $msg | Out-File -Append -FilePath $env:GITHUB_STEP_SUMMARY
        exit 0
    }
    Write-Output "$(Get-Date -Format u) GPU busy ($($gpu.MemoryGb) GB, $($gpu.Utilization) %); waiting before $Label."
    Start-Sleep -Seconds ([math]::Max(1, [math]::Min(60, (Get-RemainingSeconds $deadline))))
}
