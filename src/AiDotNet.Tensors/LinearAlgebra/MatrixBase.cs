global using System.Text;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using MA = AiDotNet.Tensors.Helpers.MatrixAllocator;
using VA = AiDotNet.Tensors.Helpers.VectorAllocator;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Base class for matrix operations in the AiDotNet library.
/// </summary>
/// <typeparam name="T">The numeric type of the matrix elements.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A matrix is a rectangular array of numbers arranged in rows and columns.
/// Matrices are fundamental in machine learning for representing data and transformations.</para>
/// </remarks>
public abstract class MatrixBase<T> : Helpers.IHostSyncOwner
{
    /// <summary>
    /// The internal memory storing matrix data in a flattened row-major format.
    /// </summary>
    /// <remarks>
    /// <para><b>Migration Note:</b> This field replaces the previous T[] _data field.
    /// Memory&lt;T&gt; provides zero-copy slicing, better Span&lt;T&gt; interop, and integration with memory pooling.</para>
    /// </remarks>
    protected readonly Memory<T> _memory;
    internal readonly T[]? _cachedArray;
    private long _version;

    /// <summary>Host-sync state of this matrix's host array, shared with its aliases (see <see cref="Helpers.HostSync"/>).</summary>
    private Helpers.HostSync? _hostSync;

    private object HostSyncKey()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // An EMPTY backing (a GPU-resident storage before its host array exists) reports the shared
        // Array.Empty<T>() instance: keying by it would make every such storage share one state.
        if (_cachedArray is { Length: > 0 }) return _cachedArray;
        if (_memory.Length > 0 && MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)_memory, out var segment)
            && segment.Array is not null)
            return segment.Array;
        return this;
    }

    Helpers.HostSync Helpers.IHostSyncOwner.GetOrCreateHostSync()
    {
        if (_hostSync is { } cached) return cached;
        var key = HostSyncKey();
        // No host array yet (a GPU-resident result): nothing can alias this storage until its array appears and the
        // state is adopted into that array's entry, so the state lives on this object alone. No weak-table entry: that
        // dependent handle was the dominant cost of every GPU result (3.2 us on one thread, 45+ us at eight).
        if (ReferenceEquals(key, this))
        {
            var created = Helpers.HostSync.CreateUnshared();
            return Interlocked.CompareExchange(ref _hostSync, created, null) ?? created;
        }
        return _hostSync = Helpers.HostSync.ForArray(key);
    }

    Helpers.HostSync? Helpers.IHostSyncOwner.FindHostSync()
    {
        if (_hostSync is { } cached) return cached;
        var key = HostSyncKey();
        if (ReferenceEquals(key, this)) return null;   // an unshared state is always cached on its owner
        var found = Helpers.HostSync.FindForArray(key);
        if (found is not null) _hostSync = found;
        return found;
    }

    /// <summary>
    /// Makes this storage's host array current: runs its pending device download once (shared with every alias,
    /// including segment views of a larger array). A field read when nothing is pending.
    /// </summary>
    internal void SyncHostFromDevice()
    {
        if (!Helpers.HostSync.AnyExists) return;
        ((Helpers.IHostSyncOwner)this).FindHostSync()?.MakeHostCurrent();
    }

    /// <summary>
    /// If this matrix was created from a pooled array, holds a reference to it for return.
    /// Null for non-pooled matrices.
    /// </summary>
    private T[]? _pooledArray;

    /// <summary>
    /// The owner of this matrix's array when it is a tracked result buffer (see <see cref="Helpers.ResultBufferTracker"/>).
    /// Holding it keeps the array from being recycled while this matrix exists; null otherwise.
    /// </summary>
    internal Helpers.ResultBufferOwner? ResultOwner;

    /// <summary>
    /// Gets the pooled array backing this matrix, or null if not pooled.
    /// </summary>
    internal T[]? PooledArray => _pooledArray;

    /// <summary>Test hook: this matrix's storage without the escape mark (identity checks in recycling tests).</summary>
    internal ReadOnlyMemory<T> AsMemoryUnmarkedForTests() => _memory;

    /// <summary>
    /// Detaches the pooled array reference so it can be safely returned to the pool.
    /// After calling this, the matrix still works but the array won't be returned again.
    /// </summary>
    internal void DetachPooledArray()
    {
        _pooledArray = null;
    }

    /// <summary>
    /// Sets the pooled array reference for tracking. Used by allocator factories.
    /// </summary>
    internal void SetPooledArray(T[] pooledArray)
    {
        _pooledArray = pooledArray;
    }


    /// <summary>
    /// The number of rows in the matrix.
    /// </summary>
    protected readonly int _rows;

    /// <summary>
    /// The number of columns in the matrix.
    /// </summary>
    protected readonly int _cols;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    protected static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Version counter for tracking mutations on the matrix data.
    /// </summary>
    internal long Version => Interlocked.Read(ref _version);

    /// <summary>
    /// Marks the matrix as mutated to invalidate cached views.
    /// </summary>
    protected void MarkDirty()
    {
        Interlocked.Increment(ref _version);
    }

    /// <summary>
    /// Gets a reference to the underlying array without copying when possible.
    /// </summary>
    internal T[] GetDataArray()
    {
        ResultOwner?.MarkEscaped(); // raw access: see AsSpan
        return GetDataArrayUnmarked();
    }

    /// <summary>
    /// <see cref="GetDataArray"/> without the escape mark, for a caller that keeps this matrix alive while it uses the
    /// array (an op writing the result it returns, or reading an input it holds with a <see cref="KeepAliveScope"/>).
    /// </summary>
    internal T[] GetDataArrayUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // If a deferred GPU download is pending, materialize now: callers
        // of GetDataArray either read the data directly or pass it to code
        // that does (host-side serialization, base CPU ops, etc.). The
        // GPU-cache-lookup path uses GetBackingArrayUnsafe() instead, which
        // returns the same array WITHOUT triggering the download.
        if (_cachedArray is not null)
        {
            SyncHostFromDevice();
            return _cachedArray;
        }

        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)_memory, out var segment) && segment.Array is not null)
        {
            if (segment.Offset == 0)
            {
                SyncHostFromDevice();
                return segment.Array;
            }
        }

        return _memory.ToArray();
    }

    /// <summary>
    /// Gets the backing array reference WITHOUT triggering deferred GPU
    /// materialization. Used by DirectGpuTensorEngine to look up an existing
    /// GPU buffer in the activation cache (key = array identity); the matrix
    /// data may still be unmaterialized in CPU memory but the GPU buffer is
    /// the source of truth. Never read from the returned array directly —
    /// values may be stale or uninitialized until the deferred materializer
    /// has fired.
    /// </summary>
    internal T[]? GetBackingArrayUnsafe()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ResultOwner?.MarkEscaped(); // raw access: see AsSpan
        if (_cachedArray is not null)
            return _cachedArray;

        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)_memory, out var segment)
            && segment.Array is not null && segment.Offset == 0)
        {
            return segment.Array;
        }

        return null;
    }

    /// <summary>
    /// Tries to get the backing array of this matrix's memory. Returns false if
    /// the memory is not backed by a full array (sliced, pinned, etc.), in which
    /// case mutating callers must use alternative paths to avoid detached copies.
    /// </summary>
    internal bool TryGetBackingArray(out T[] array)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ResultOwner?.MarkEscaped(); // raw access: see AsSpan
        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)_memory, out var segment) && segment.Array is not null)
        {
            if (segment.Offset == 0 && segment.Count == segment.Array.Length)
            {
                array = segment.Array;
                return true;
            }
        }

        array = Array.Empty<T>();
        return false;
    }

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Creates a new matrix with the specified dimensions.
    /// </summary>
    /// <param name="rows">Number of rows in the matrix.</param>
    /// <param name="cols">Number of columns in the matrix.</param>
    /// <exception cref="ArgumentException">Thrown when rows or columns are not positive.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This constructor creates an empty matrix with the given size.
    /// For example, a matrix with 3 rows and 2 columns would look like:
    /// [0, 0]
    /// [0, 0]
    /// [0, 0]
    /// where each value is initially the default value for type T.</para>
    /// </remarks>
    protected MatrixBase(int rows, int cols)
    {
        if (rows < 0) throw new ArgumentException("Rows must be non-negative", nameof(rows));
        if (cols < 0) throw new ArgumentException("Columns must be non-negative", nameof(cols));

        this._rows = rows;
        this._cols = cols;
        var arr = new T[rows * cols];
        this._memory = arr;
        this._cachedArray = arr;
    }

    /// <summary>
    /// Creates a new matrix with the specified dimensions, optionally skipping zero-initialization.
    /// Only use skipZeroInit when the caller will immediately overwrite all elements.
    /// </summary>
    protected MatrixBase(int rows, int cols, bool skipZeroInit)
    {
        if (rows < 0) throw new ArgumentException("Rows must be non-negative", nameof(rows));
        if (cols < 0) throw new ArgumentException("Columns must be non-negative", nameof(cols));

        this._rows = rows;
        this._cols = cols;
        T[] arr;
#if NET5_0_OR_GREATER
        if (skipZeroInit)
            arr = GC.AllocateUninitializedArray<T>(rows * cols);
        else
            arr = new T[rows * cols];
#else
        arr = new T[rows * cols];
#endif
        this._memory = arr;
        this._cachedArray = arr;
    }

    /// <summary>
    /// Creates a new matrix from an existing Memory&lt;T&gt; backing store.
    /// </summary>
    /// <param name="memory">The memory to use as the matrix's backing store.</param>
    /// <param name="rows">Number of rows in the matrix.</param>
    /// <param name="cols">Number of columns in the matrix.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a matrix that uses existing memory without copying.
    /// This is useful for zero-copy operations and integration with memory pooling.</para>
    /// </remarks>
    protected MatrixBase(Memory<T> memory, int rows, int cols)
    {
        if (memory.Length != rows * cols)
            throw new ArgumentException($"Memory length ({memory.Length}) must equal rows * cols ({rows * cols})");

        this._rows = rows;
        this._cols = cols;
        this._memory = memory;
        // A zero-copy wrap of a tracked result's array (of any type, at any offset) shares that result's owner.
        this.ResultOwner = Helpers.ResultBufferTracker.Find((ReadOnlyMemory<T>)memory);
        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)memory, out var segment)
            && segment.Array is not null && segment.Offset == 0)
        {
            this._cachedArray = segment.Array;
        }
    }

    /// <summary>
    /// Creates a matrix from a collection of row values.
    /// </summary>
    /// <param name="values">A collection where each inner collection represents a row of the matrix.</param>
    /// <exception cref="ArgumentException">Thrown when rows have different lengths.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This constructor creates a matrix from a list of lists, where each inner list
    /// represents one row of the matrix. All rows must have the same number of elements.</para>
    /// <para><b>Performance:</b> Uses vectorized Copy operation for each row (3-5x faster than element-by-element loops).</para>
    /// </remarks>
    protected MatrixBase(IEnumerable<IEnumerable<T>> values)
    {
        if (values is null)
        {
            throw new ArgumentNullException(nameof(values), "Values collection cannot be null.");
        }

        // Fast path: avoid cloning each row array when the caller passed T[][] / List<T[]> / IReadOnlyList<T[]>.
        if (values is IReadOnlyList<T[]> rowArrays)
        {
            if (rowArrays.Count == 0)
            {
                throw new ArgumentException("Values collection cannot be empty.", nameof(values));
            }
            var firstRow = rowArrays[0] ?? throw new ArgumentException("Row cannot be null.", nameof(values));
            this._rows = rowArrays.Count;
            this._cols = firstRow.Length;
            if (_cols == 0)
            {
                throw new ArgumentException("All rows must have at least one column.", nameof(values));
            }
            var fastArr = new T[_rows * _cols];
            this._memory = fastArr;
            this._cachedArray = fastArr;
            for (int i = 0; i < _rows; i++)
            {
                var row = rowArrays[i] ?? throw new ArgumentException("Row cannot be null.", nameof(values));
                if (row.Length != _cols)
                {
                    throw new ArgumentException("All rows must have the same number of columns.", nameof(values));
                }
                var destRow = _memory.Span.Slice(i * _cols, _cols);
                _numOps.Copy(new ReadOnlySpan<T>(row), destRow);
            }
            return;
        }

        var valuesList = new List<T[]>();
        foreach (var v in values)
        {
            if (v is null) throw new ArgumentException("Row cannot be null.", nameof(values));
            if (v is T[] existingArr)
            {
                valuesList.Add((T[])existingArr.Clone());
            }
            else if (v is ICollection<T> col)
            {
                var rowCopy = new T[col.Count];
                col.CopyTo(rowCopy, 0);
                valuesList.Add(rowCopy);
            }
            else
            {
                valuesList.Add(v.ToArray());
            }
        }

        if (valuesList.Count == 0)
        {
            throw new ArgumentException("Values collection cannot be empty.", nameof(values));
        }

        this._rows = valuesList.Count;
        this._cols = valuesList[0].Length;

        if (_cols == 0)
        {
            throw new ArgumentException("All rows must have at least one column.", nameof(values));
        }

        var arr = new T[_rows * _cols];
        this._memory = arr;
        this._cachedArray = arr;

        for (int i = 0; i < _rows; i++)
        {
            var row = valuesList[i];
            if (row.Length != _cols)
            {
                throw new ArgumentException("All rows must have the same number of columns.", nameof(values));
            }

            // Use vectorized Copy operation to copy entire row at once
            var destRow = _memory.Span.Slice(i * _cols, _cols);
            _numOps.Copy(new ReadOnlySpan<T>(row), destRow);
        }
    }

    /// <summary>
    /// Creates a matrix from a 2D array.
    /// </summary>
    /// <param name="data">The 2D array containing matrix values.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This constructor creates a matrix from a 2D array (an array of arrays).
    /// The first dimension represents rows, and the second dimension represents columns.</para>
    /// <para><b>Performance:</b> Uses vectorized Copy operation for each row (3-5x faster than element-by-element loops).</para>
    /// </remarks>
    protected MatrixBase(T[,] data)
    {
        if (data is null)
        {
            throw new ArgumentNullException(nameof(data), "Data array cannot be null.");
        }

        this._rows = data.GetLength(0);
        this._cols = data.GetLength(1);

        if (_rows == 0 || _cols == 0)
        {
            throw new ArgumentException("Data array cannot have zero rows or columns.", nameof(data));
        }

        var arr2d = new T[_rows * _cols];
        this._memory = arr2d;
        this._cachedArray = arr2d;

        // Reuse a single buffer to avoid allocating a new array per row
        var sourceRow = new T[_cols];

        // Copy row by row using vectorized Copy operations
        for (int i = 0; i < _rows; i++)
        {
            for (int j = 0; j < _cols; j++)
            {
                sourceRow[j] = data[i, j];
            }
            var destRow = _memory.Span.Slice(i * _cols, _cols);
            _numOps.Copy(new ReadOnlySpan<T>(sourceRow), destRow);
        }
    }

    /// <summary>
    /// Gets the number of rows in the matrix.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The number of rows is the height of the matrix.</para>
    /// </remarks>
    public int Rows => _rows;

    /// <summary>
    /// Gets the number of columns in the matrix.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The number of columns is the width of the matrix.</para>
    /// </remarks>
    public int Columns => _cols;

    /// <summary>
    /// Checks if the matrix is empty (has zero rows or columns).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> An empty matrix has either no rows or no columns.</para>
    /// </remarks>
    public bool IsEmpty => Rows == 0 || Columns == 0;

    /// <summary>
    /// Gets or sets the element at the specified position in the matrix.
    /// </summary>
    /// <param name="row">The row index (zero-based).</param>
    /// <param name="col">The column index (zero-based).</param>
    /// <returns>The value at the specified position.</returns>
    /// <exception cref="IndexOutOfRangeException">Thrown when indices are out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This indexer allows you to access or change individual elements in the matrix.
    /// For example, matrix[2, 3] accesses the element in the 3rd row and 4th column (since indices start at 0).</para>
    /// </remarks>
    public virtual T this[int row, int col]
    {
        get
        {
            ValidateIndices(row, col);
            // A Matrix returned by a deferred GPU op holds an uninitialized
            // backing array whose values only get populated when its
            // HostSync callback fires. The span accessors
            // already trigger materialization; the indexer was bypassing it,
            // so matrix[i,j] silently read zeros until something else hit
            // the deferred path. Mirror AsSpan's TryMaterialize call here.
            SyncHostFromDevice();
            return _memory.Span[row * _cols + col];
        }
        set
        {
            ValidateIndices(row, col);
            // Writers must observe materialized data too — a read-modify-write
            // pattern (`m[i,j] += x`) reads the slot first and would otherwise
            // overwrite the not-yet-downloaded GPU result with `0 + x`.
            SyncHostFromDevice();
            MarkDirty();
            _memory.Span[row * _cols + col] = value;
        }
    }

    /// <summary>
    /// Creates a matrix filled with ones.
    /// </summary>
    /// <param name="rows">Number of rows in the matrix.</param>
    /// <param name="cols">Number of columns in the matrix.</param>
    /// <returns>A matrix of the specified size filled with ones.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a matrix where every element is 1.
    /// Ones matrices are often used in machine learning for initialization or transformation purposes.</para>
    /// <para><b>Performance:</b> Uses vectorized Fill operation for SIMD acceleration (5-10x faster than loops).</para>
    /// </remarks>
    public virtual MatrixBase<T> Ones(int rows, int cols)
    {
        var result = CreateInstance(rows, cols);
        // Use vectorized Fill operation for SIMD acceleration
        _numOps.Fill(result.AsWritableSpanUnmarked(), _numOps.One);

        return result;
    }

    /// <summary>
    /// Creates a matrix filled with zeros.
    /// </summary>
    /// <param name="rows">Number of rows in the matrix.</param>
    /// <param name="cols">Number of columns in the matrix.</param>
    /// <returns>A matrix of the specified size filled with zeros.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a matrix where every element is 0.
    /// Zero matrices are commonly used as starting points for many algorithms.</para>
    /// <para><b>Performance:</b> Uses vectorized Fill operation for SIMD acceleration (5-10x faster than loops).</para>
    /// </remarks>
    public virtual MatrixBase<T> Zeros(int rows, int cols)
    {
        var result = CreateInstance(rows, cols);
        // Use vectorized Fill operation for SIMD acceleration
        _numOps.Fill(result.AsWritableSpanUnmarked(), _numOps.Zero);

        return result;
    }

    /// <summary>
    /// Creates a new matrix containing a subset of rows from this matrix.
    /// </summary>
    /// <param name="startRow">The index of the first row to include.</param>
    /// <param name="rowCount">The number of rows to include.</param>
    /// <returns>A new matrix containing the specified rows.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when row indices are invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a portion of the matrix by selecting specific rows.
    /// It's like cutting out a horizontal strip from the matrix.</para>
    /// <para><b>Performance:</b> Uses vectorized Copy operation for each row (3-5x faster than element-by-element loops).</para>
    /// </remarks>
    public virtual MatrixBase<T> Slice(int startRow, int rowCount)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (startRow < 0 || startRow >= _rows)
            throw new ArgumentOutOfRangeException(nameof(startRow));
        if (rowCount < 1 || startRow + rowCount > _rows)
            throw new ArgumentOutOfRangeException(nameof(rowCount));

        MatrixBase<T> result = MA.RentUninitialized<T>(rowCount, _cols);

        // Use vectorized Copy operation to copy entire rows at once
        for (int i = 0; i < rowCount; i++)
        {
            var sourceRow = _memory.Span.Slice((startRow + i) * _cols, _cols);
            var destRow = result._memory.Span.Slice(i * _cols, _cols);
            _numOps.Copy(sourceRow, destRow);
        }

        return result;
    }

    /// <summary>
    /// Sets the values of a column in the matrix.
    /// </summary>
    /// <param name="columnIndex">The index of the column to set.</param>
    /// <param name="vector">The vector containing values to set.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when column index is out of range.</exception>
    /// <exception cref="ArgumentException">Thrown when vector length doesn't match row count.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method replaces an entire column of the matrix with new values.
    /// The vector must have the same number of elements as the matrix has rows.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public virtual void SetColumn(int columnIndex, Vector<T> vector)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (columnIndex < 0 || columnIndex >= Columns)
            throw new ArgumentOutOfRangeException(nameof(columnIndex));
        if (vector.Length != Rows)
            throw new ArgumentException("Vector length must match matrix row count");
        MarkDirty();
        var span = _memory.Span;
        for (int i = 0; i < Rows; i++)
        {
            span[i * _cols + columnIndex] = vector[i];
        }
    }

    /// <summary>
    /// Sets the values of a row in the matrix.
    /// </summary>
    /// <param name="rowIndex">The index of the row to set.</param>
    /// <param name="vector">The vector containing values to set.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when row index is out of range.</exception>
    /// <exception cref="ArgumentException">Thrown when vector length doesn't match column count.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method replaces an entire row of the matrix with new values.
    /// The vector must have the same number of elements as the matrix has columns.</para>
    /// <para><b>Performance:</b> Uses vectorized Copy operation (3-5x faster than element-by-element assignment).</para>
    /// </remarks>
    public virtual void SetRow(int rowIndex, Vector<T> vector)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (rowIndex < 0 || rowIndex >= Rows)
            throw new ArgumentOutOfRangeException(nameof(rowIndex));
        if (vector.Length != Columns)
            throw new ArgumentException("Vector length must match matrix column count");

        // Use vectorized Copy operation to copy entire row at once
        MarkDirty();
        var destRow = _memory.Span.Slice(rowIndex * _cols, _cols);
        _numOps.Copy(vector.AsSpan(), destRow);
    }

    /// <summary>
    /// Creates an empty matrix with zero rows and columns.
    /// </summary>
    /// <returns>An empty matrix.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> An empty matrix is a matrix with no elements (0 rows and 0 columns).
    /// This is useful as a placeholder or when you need to initialize a matrix variable before determining its actual size.</para>
    /// </remarks>
    public static MatrixBase<T> Empty()
    {
        return new Matrix<T>(0, 0);
    }

    /// <summary>
    /// Gets a specific row from the matrix as a vector.
    /// </summary>
    /// <param name="row">The index of the row to retrieve.</param>
    /// <returns>A vector containing the values from the specified row.</returns>
    /// <exception cref="IndexOutOfRangeException">Thrown when the row index is out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a single row from the matrix and returns it as a vector.
    /// For example, if you have a 3x4 matrix and call GetRow(1), you'll get a vector with 4 elements containing
    /// all values from the second row (remember that indices start at 0).</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated Copy operation since rows are contiguous in memory.</para>
    /// </remarks>
    public virtual Vector<T> GetRow(int row)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ValidateIndices(row, 0);
        var result = VA.RentUninitialized<T>(_cols);
        var sourceRow = _memory.Span.Slice(row * _cols, _cols);
        _numOps.Copy(sourceRow, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Gets a specific column from the matrix as a vector.
    /// </summary>
    /// <param name="col">The index of the column to retrieve.</param>
    /// <returns>A vector containing the values from the specified column.</returns>
    /// <exception cref="IndexOutOfRangeException">Thrown when the column index is out of range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a single column from the matrix and returns it as a vector.
    /// For example, if you have a 3x4 matrix and call GetColumn(2), you'll get a vector with 3 elements containing
    /// all values from the third column (remember that indices start at 0).</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public virtual Vector<T> GetColumn(int col)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        ValidateIndices(0, col);
        var result = VA.RentUninitialized<T>(_rows);
        var destSpan = result.AsWritableSpanUnmarked();
        var srcSpan = _memory.Span;
        for (int i = 0; i < _rows; i++)
        {
            destSpan[i] = srcSpan[i * _cols + col];
        }
        return result;
    }

    /// <summary>
    /// Gets the diagonal elements of the matrix as a vector.
    /// </summary>
    /// <returns>A vector containing the diagonal elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The diagonal of a matrix consists of the elements where the row index equals the column index
    /// (e.g., positions [0,0], [1,1], [2,2], etc.). This method extracts these elements into a vector.
    /// The length of the diagonal vector will be the minimum of the matrix's row and column counts.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public virtual Vector<T> Diagonal()
    {
        int minDimension = Math.Min(Rows, Columns);
        var diagonal = VA.RentUninitialized<T>(minDimension);

        for (int i = 0; i < minDimension; i++)
        {
            diagonal[i] = this[i, i];
        }

        return diagonal;
    }

    /// <summary>
    /// Creates a submatrix by extracting a rectangular portion of this matrix.
    /// </summary>
    /// <param name="startRow">The starting row index (inclusive).</param>
    /// <param name="startCol">The starting column index (inclusive).</param>
    /// <param name="numRows">The number of rows to extract.</param>
    /// <param name="numCols">The number of columns to extract.</param>
    /// <returns>A new matrix containing the specified portion of this matrix.</returns>
    /// <exception cref="ArgumentException">Thrown when the specified region is outside the bounds of the matrix.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method extracts a rectangular portion of the matrix.
    /// Think of it like cutting out a rectangular section from the original matrix.
    /// For example, SubMatrix(1, 2, 3, 2) would extract a 3ÃƒÂ¯Ã‚Â¿Ã‚Â½2 matrix starting from position [1,2]
    /// (the 2nd row and 3rd column, since indices start at 0).</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Matrix<T> SubMatrix(int startRow, int startCol, int numRows, int numCols)
    {
        if (startRow < 0 || startCol < 0 || startRow + numRows > Rows || startCol + numCols > Columns)
        {
            throw new ArgumentException("Invalid submatrix dimensions");
        }

        var subMatrix = MA.RentUninitialized<T>(numRows, numCols);

        for (int i = 0; i < numRows; i++)
        {
            for (int j = 0; j < numCols; j++)
            {
                subMatrix[i, j] = this[startRow + i, startCol + j];
            }
        }

        return subMatrix;
    }

    /// <summary>
    /// Creates a submatrix by extracting specific rows and columns from this matrix.
    /// </summary>
    /// <param name="startRow">The starting row index (inclusive).</param>
    /// <param name="endRow">The ending row index (exclusive).</param>
    /// <param name="columnIndices">The list of column indices to include.</param>
    /// <returns>A new matrix containing the specified rows and columns.</returns>
    /// <exception cref="ArgumentException">Thrown when the specified indices are invalid.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a new matrix by selecting specific rows and columns from the original matrix.
    /// It takes all rows from startRow up to (but not including) endRow, and only includes the columns specified in columnIndices.
    /// This is useful when you need to work with a specific subset of your data.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public Matrix<T> SubMatrix(int startRow, int endRow, List<int> columnIndices)
    {
        if (columnIndices is null)
        {
            throw new ArgumentNullException(nameof(columnIndices), "Column indices list cannot be null.");
        }

        if (startRow < 0 || endRow > Rows || startRow >= endRow)
        {
            throw new ArgumentException("Invalid row indices");
        }

        for (int ci = 0; ci < columnIndices.Count; ci++)
        {
            int colIdx = columnIndices[ci];
            if (colIdx < 0 || colIdx >= Columns)
            {
                throw new ArgumentException("Invalid column indices");
            }
        }

        int numRows = endRow - startRow;
        int numCols = columnIndices.Count;

        var subMatrix = MA.RentUninitialized<T>(numRows, numCols);

        for (int i = 0; i < numRows; i++)
        {
            for (int j = 0; j < numCols; j++)
            {
                subMatrix[i, j] = this[startRow + i, columnIndices[j]];
            }
        }

        return subMatrix;
    }

    /// <summary>
    /// Performs element-wise multiplication with another matrix and returns the sum of all products.
    /// </summary>
    /// <param name="other">The matrix to multiply with.</param>
    /// <returns>The sum of all element-wise products.</returns>
    /// <exception cref="ArgumentException">Thrown when matrices have different dimensions.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method multiplies each element of this matrix with the corresponding element
    /// in the other matrix, then adds up all these products to produce a single value.
    /// This is also known as the Frobenius inner product of two matrices.
    /// Both matrices must have exactly the same shape (same number of rows and columns).</para>
    /// </remarks>
    #if NETCOREAPP
    [MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    public virtual T ElementWiseMultiplyAndSum(MatrixBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (Rows != other.Rows || Columns != other.Columns)
        {
            throw new ArgumentException("Matrices must have the same dimensions for element-wise multiplication.");
        }

        // Use vectorized Dot product for SIMD acceleration (10-15x faster with AVX2)
        // Dot computes sum(x[i] * y[i]) which is exactly element-wise multiply and sum
        return _numOps.Dot(_memory.Span, other._memory.Span);
    }

    /// <summary>
    /// Adds another matrix to this matrix.
    /// </summary>
    /// <param name="other">The matrix to add.</param>
    /// <returns>A new matrix containing the sum.</returns>
    /// <exception cref="ArgumentException">Thrown when matrices have different dimensions.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method adds each element of the other matrix to the corresponding element
    /// in this matrix. Both matrices must have exactly the same shape (same number of rows and columns).
    /// The result is a new matrix of the same size where each element is the sum of the corresponding elements
    /// from the two input matrices.</para>
    /// </remarks>
    #if NETCOREAPP
    [MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    public virtual MatrixBase<T> Add(MatrixBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (_rows != other.Rows || _cols != other.Columns)
            throw new ArgumentException("Matrix dimensions must match for addition.");

        var result = CreateInstance(_rows, _cols);
        var dst = result.AsWritableSpanUnmarked();
        if (dst.Length >= ElementwiseParallelMinLength)
        {
            Memory<T> a = _memory, b = other._memory, r = result._memory;
            CpuParallelSettings.ParallelForChunks(dst.Length, ElementwiseParallelGrain(dst.Length),
                (start, count) => _numOps.Add(a.Span.Slice(start, count), b.Span.Slice(start, count), r.Span.Slice(start, count)));
            return result;
        }

        // Use vectorized Add operation for SIMD acceleration (5-15x faster with AVX2)
        _numOps.Add(_memory.Span, other._memory.Span, dst);

        return result;
    }

    /// <summary>
    /// Adds another matrix to this matrix in-place, modifying this matrix.
    /// </summary>
    /// <param name="other">The matrix to add.</param>
    /// <exception cref="ArgumentException">Thrown when matrices have different dimensions.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adds another matrix to this matrix, modifying the current matrix
    /// instead of creating a new one. This is more memory-efficient when you don't need to preserve
    /// the original matrix.</para>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated addition.</para>
    /// </remarks>
    #if NETCOREAPP
    [MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    public virtual void AddInPlace(MatrixBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (_rows != other.Rows || _cols != other.Columns)
            throw new ArgumentException("Matrix dimensions must match for addition.");

        MarkDirty();
#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other._cachedArray;
        if (arr is not null && otherArr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                var dArr = Unsafe.As<T[], double[]>(ref arr);
                var dOther = Unsafe.As<T[], double[]>(ref otherArr);
                SimdKernels.VectorAdd((ReadOnlySpan<double>)dOther, (ReadOnlySpan<double>)dArr, dArr);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                var fArr = Unsafe.As<T[], float[]>(ref arr);
                var fOther = Unsafe.As<T[], float[]>(ref otherArr);
                SimdKernels.VectorAdd((ReadOnlySpan<float>)fOther, (ReadOnlySpan<float>)fArr, fArr);
                return;
            }
        }
#endif
        _numOps.Add(_memory.Span, other._memory.Span, _memory.Span);
    }

    /// <summary>
    /// Adds another matrix to this matrix, storing the result in the destination span.
    /// </summary>
    /// <param name="other">The matrix to add.</param>
    /// <param name="destination">The span to store the result in (must be at least rows*cols in size).</param>
    /// <exception cref="ArgumentException">Thrown when matrices have different dimensions or destination is too small.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated addition.</para>
    /// </remarks>
    public virtual void Add(MatrixBase<T> other, Span<T> destination)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (_rows != other.Rows || _cols != other.Columns)
            throw new ArgumentException("Matrix dimensions must match for addition.");
        if (destination.Length < _rows * _cols)
            throw new ArgumentException("Destination span is too small", nameof(destination));

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other._cachedArray;
        if (arr is not null && otherArr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                ref T sd = ref MemoryMarshal.GetReference(destination);
                var logicalLen = _rows * _cols;
                SimdKernels.VectorAdd(
                    (ReadOnlySpan<double>)Unsafe.As<T[], double[]>(ref arr),
                    (ReadOnlySpan<double>)Unsafe.As<T[], double[]>(ref otherArr),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, double>(ref sd), logicalLen));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                ref T sd = ref MemoryMarshal.GetReference(destination);
                var logicalLen = _rows * _cols;
                SimdKernels.VectorAdd(
                    (ReadOnlySpan<float>)Unsafe.As<T[], float[]>(ref arr),
                    (ReadOnlySpan<float>)Unsafe.As<T[], float[]>(ref otherArr),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, float>(ref sd), logicalLen));
                return;
            }
        }
#endif
        _numOps.Add(_memory.Span, other._memory.Span, destination);
    }

    /// <summary>
    /// Subtracts another matrix from this matrix.
    /// </summary>
    /// <param name="other">The matrix to subtract.</param>
    /// <returns>A new matrix containing the difference.</returns>
    /// <exception cref="ArgumentException">Thrown when matrices have different dimensions.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method subtracts each element of the other matrix from the corresponding element
    /// in this matrix. Both matrices must have exactly the same shape (same number of rows and columns).
    /// The result is a new matrix of the same size where each element is the difference between the corresponding elements
    /// from the two input matrices.</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated operations (5-15x faster with AVX2).</para>
    /// </remarks>
    #if NETCOREAPP
    [MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    public virtual MatrixBase<T> Subtract(MatrixBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (_rows != other.Rows || _cols != other.Columns)
            throw new ArgumentException("Matrix dimensions must match for subtraction.");

        var result = CreateInstance(_rows, _cols);
        var dst = result.AsWritableSpanUnmarked();
        if (dst.Length >= ElementwiseParallelMinLength)
        {
            Memory<T> a = _memory, b = other._memory, r = result._memory;
            CpuParallelSettings.ParallelForChunks(dst.Length, ElementwiseParallelGrain(dst.Length),
                (start, count) => _numOps.Subtract(a.Span.Slice(start, count), b.Span.Slice(start, count), r.Span.Slice(start, count)));
            return result;
        }

        _numOps.Subtract(_memory.Span, other._memory.Span, dst);
        return result;
    }

    /// <summary>
    /// Subtracts another matrix from this matrix in-place, modifying this matrix.
    /// </summary>
    /// <param name="other">The matrix to subtract.</param>
    /// <exception cref="ArgumentException">Thrown when matrices have different dimensions.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated subtraction.</para>
    /// </remarks>
    #if NETCOREAPP
    [MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    public virtual void SubtractInPlace(MatrixBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (_rows != other.Rows || _cols != other.Columns)
            throw new ArgumentException("Matrix dimensions must match for subtraction.");

        MarkDirty();
#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other._cachedArray;
        if (arr is not null && otherArr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                var dArr = Unsafe.As<T[], double[]>(ref arr);
                var dOther = Unsafe.As<T[], double[]>(ref otherArr);
                SimdKernels.VectorSubtract((ReadOnlySpan<double>)dArr, (ReadOnlySpan<double>)dOther, dArr);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                var fArr = Unsafe.As<T[], float[]>(ref arr);
                var fOther = Unsafe.As<T[], float[]>(ref otherArr);
                SimdKernels.VectorSubtract((ReadOnlySpan<float>)fArr, (ReadOnlySpan<float>)fOther, fArr);
                return;
            }
        }
#endif
        _numOps.Subtract(_memory.Span, other._memory.Span, _memory.Span);
    }

    /// <summary>
    /// Subtracts another matrix from this matrix, storing the result in the destination span.
    /// </summary>
    /// <param name="other">The matrix to subtract.</param>
    /// <param name="destination">The span to store the result in (must be at least rows*cols in size).</param>
    /// <exception cref="ArgumentException">Thrown when matrices have different dimensions or destination is too small.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated subtraction.</para>
    /// </remarks>
    public virtual void Subtract(MatrixBase<T> other, Span<T> destination)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (_rows != other.Rows || _cols != other.Columns)
            throw new ArgumentException("Matrix dimensions must match for subtraction.");
        if (destination.Length < _rows * _cols)
            throw new ArgumentException("Destination span is too small", nameof(destination));

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other._cachedArray;
        if (arr is not null && otherArr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                ref T sd = ref MemoryMarshal.GetReference(destination);
                var logicalLen = _rows * _cols;
                SimdKernels.VectorSubtract(
                    (ReadOnlySpan<double>)Unsafe.As<T[], double[]>(ref arr),
                    (ReadOnlySpan<double>)Unsafe.As<T[], double[]>(ref otherArr),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, double>(ref sd), logicalLen));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                ref T sd = ref MemoryMarshal.GetReference(destination);
                var logicalLen = _rows * _cols;
                SimdKernels.VectorSubtract(
                    (ReadOnlySpan<float>)Unsafe.As<T[], float[]>(ref arr),
                    (ReadOnlySpan<float>)Unsafe.As<T[], float[]>(ref otherArr),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, float>(ref sd), logicalLen));
                return;
            }
        }
#endif
        _numOps.Subtract(_memory.Span, other._memory.Span, destination);
    }

    /// <summary>
    /// Multiplies this matrix by another matrix.
    /// </summary>
    /// <param name="other">The matrix to multiply with.</param>
    /// <returns>A new matrix containing the product.</returns>
    /// <exception cref="ArgumentException">Thrown when the number of columns in this matrix doesn't equal the number of rows in the other matrix.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> Matrix multiplication is different from regular multiplication.
    /// For two matrices to be multiplied, the first matrix must have the same number of columns as the second matrix has rows.
    /// The result will be a new matrix with the same number of rows as the first matrix and the same number of columns as the second matrix.
    /// Each element in the result is calculated by multiplying corresponding elements in a row of the first matrix with a column of the second matrix and summing them up.</para>
    /// <para><b>Performance:</b> Uses cache-oblivious recursive divide-and-conquer algorithm.
    /// Automatically adapts to all cache levels without manual tuning. Base case uses SIMD-accelerated dot products.</para>
    /// </remarks>
    #if NETCOREAPP
    [MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    public virtual MatrixBase<T> Multiply(MatrixBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (_cols != other.Rows)
            throw new ArgumentException("Number of columns in the first matrix must equal the number of rows in the second matrix.");

        var result = CreateInstance(_rows, other.Columns);
        int M = _rows;
        int N = other.Columns;
        int K = _cols;

        if (MatrixMultiplyHelper.TryGemm(_memory, 0, other._memory, 0, result._memory, 0, M, K, N))
        {
            MatrixMultiplyHelper.TraceMatmul("BLAS", M, N, K);
            return result;
        }

        // The BLOCKED and RECURSIVE fallbacks accumulate into the result (C += A·B), so it must start
        // at zero. CreateInstance returns RentUninitialized (pooled) memory whose stale contents would
        // otherwise corrupt the accumulation — a source of non-deterministic results under buffer
        // reuse. (The BLAS path above overwrites every element with beta = 0 and so skips this.)
        result._memory.Span.Clear();

        if (MatrixMultiplyHelper.ShouldUseBlocked<T>(M, K, N))
        {
            MatrixMultiplyHelper.TraceMatmul("BLOCKED", M, N, K);
            MatrixMultiplyHelper.MultiplyBlocked(_numOps, _memory, other._memory, result._memory, M, K, N, K, N, N);
            return result;
        }

        // Cache-oblivious recursion, parallelized across a flat grid of disjoint C-tiles through
        // the persistent worker pool — write directly into result's backing array.
        MatrixMultiplyHelper.TraceMatmul("RECURSIVE", M, N, K);
        using var resultDataLease = result.LeaseArray();
        var resultData = resultDataLease.Array;
        // GetDataArray() hands back the live backing array when the memory is a full array (offset 0) —
        // no per-multiply full-matrix copy — and falls back to ToArray() only for sliced/non-array-backed
        // memory. MultiplyParallel only READS a and b (it writes into resultData), so sharing the backing
        // store is safe and avoids the two allocations the previous _memory.ToArray() calls made per call.
        MultiplyParallel(GetDataArray(), other.GetDataArray(), resultData, M, K, N);

        return result;
    }

    /// <summary>
    /// Parallel driver for the cache-oblivious recursive multiply: partitions C into a flat grid
    /// of disjoint Tile×Tile blocks and dispatches them through the persistent worker pool as a
    /// SINGLE fan-out (PR #762), each block computing its full-K product via the serial recursion.
    /// One dispatch (not nested fork-join) means no reentrancy collapse; disjoint C blocks each walk
    /// k = 0..K-1 in ascending order, so the result is bit-identical to a purely serial run.
    /// </summary>
    private void MultiplyParallel(T[] a, T[] b, T[] c, int M, int K, int N)
    {
        const int Tile = 128; // C-block edge — big enough to amortize dispatch, small enough to fan out.
        int mTiles = (M + Tile - 1) / Tile;
        int nTiles = (N + Tile - 1) / Tile;
        int totalTiles = mTiles * nTiles;

        // Grain gate: a single tile, or a product below the pool's serial threshold, runs inline
        // (no dispatch) — matching the pool's own small-op fallback used elsewhere.
        if (totalTiles <= 1 || (long)M * N * K < PersistentParallelExecutor.DefaultSerialGrainSize)
        {
            MultiplyRecursive(a, b, c, 0, 0, 0, 0, 0, 0, M, K, N, K, N, N);
            return;
        }

        int nTilesLocal = nTiles;
        PersistentParallelExecutor.Instance.Execute(totalTiles, tileIdx =>
        {
            int ti = tileIdx / nTilesLocal;
            int tj = tileIdx - ti * nTilesLocal;
            int mStart = ti * Tile; int mLen = Math.Min(Tile, M - mStart);
            int nStart = tj * Tile; int nLen = Math.Min(Tile, N - nStart);
            // C[mStart..+mLen, nStart..+nLen] = A[mStart.., 0..K] * B[0..K, nStart..], full K in order.
            MultiplyRecursive(a, b, c, mStart, 0, 0, nStart, mStart, nStart, mLen, K, nLen, K, N, N);
        });
    }

    /// <summary>
    /// Cache-oblivious recursive matrix multiplication using divide-and-conquer with parallel execution.
    /// A[aRowStart:aRowStart+m, aColStart:aColStart+k] * B[bRowStart:bRowStart+k, bColStart:bColStart+n]
    /// += C[cRowStart:cRowStart+m, cColStart:cColStart+n]
    /// Independent subproblems are executed in parallel for better performance on multi-core systems.
    /// </summary>
    private void MultiplyRecursive(
        T[] a, T[] b, T[] c,
        int aRowStart, int aColStart,
        int bRowStart, int bColStart,
        int cRowStart, int cColStart,
        int m, int k, int n,
        int aStride, int bStride, int cStride)
    {
        const int BaseThreshold = 64; // Threshold for base case

        // Base case: use optimized kernel
        if (m <= BaseThreshold && k <= BaseThreshold && n <= BaseThreshold)
        {
            MultiplyKernel(a, b, c, aRowStart, aColStart, bRowStart, bColStart, cRowStart, cColStart, m, k, n, aStride, bStride, cStride);
            return;
        }

        // Serial cache-oblivious divide-and-conquer. Parallelism is applied ONCE at the top
        // level by MultiplyParallel (a flat grid of disjoint C-tiles dispatched through the
        // persistent worker pool, PR #762), so this routine recurses purely serially — it always
        // runs inside a pool participant, where a nested dispatch would collapse to serial anyway.
        if (m >= k && m >= n)
        {
            // Split A horizontally: [A1; A2] * B = [A1*B; A2*B] (disjoint C rows).
            int m1 = m / 2;
            int m2 = m - m1;
            MultiplyRecursive(a, b, c, aRowStart, aColStart, bRowStart, bColStart, cRowStart, cColStart, m1, k, n, aStride, bStride, cStride);
            MultiplyRecursive(a, b, c, aRowStart + m1, aColStart, bRowStart, bColStart, cRowStart + m1, cColStart, m2, k, n, aStride, bStride, cStride);
        }
        else if (n >= k)
        {
            // Split B vertically: A * [B1 B2] = [A*B1 A*B2] (disjoint C columns).
            int n1 = n / 2;
            int n2 = n - n1;
            MultiplyRecursive(a, b, c, aRowStart, aColStart, bRowStart, bColStart, cRowStart, cColStart, m, k, n1, aStride, bStride, cStride);
            MultiplyRecursive(a, b, c, aRowStart, aColStart, bRowStart, bColStart + n1, cRowStart, cColStart + n1, m, k, n2, aStride, bStride, cStride);
        }
        else
        {
            // Split A vertically and B horizontally: A = [A1 A2], B = [B1; B2], A*B = A1*B1 + A2*B2
            // Both subproblems accumulate into the same C - CANNOT run in parallel
            int k1 = k / 2;
            int k2 = k - k1;

            // A1 * B1 -> C (accumulate)
            MultiplyRecursive(a, b, c, aRowStart, aColStart, bRowStart, bColStart, cRowStart, cColStart, m, k1, n, aStride, bStride, cStride);

            // A2 * B2 -> C (accumulate)
            MultiplyRecursive(a, b, c, aRowStart, aColStart + k1, bRowStart + k1, bColStart, cRowStart, cColStart, m, k2, n, aStride, bStride, cStride);
        }
    }

    /// <summary>
    /// Optimized base-case kernel for matrix multiplication using SIMD-accelerated FMA operations.
    /// Uses i-k-j loop order for optimal cache usage and vectorized MultiplyAdd for the inner loop.
    /// </summary>
    private void MultiplyKernel(
        T[] a, T[] b, T[] c,
        int aRowStart, int aColStart,
        int bRowStart, int bColStart,
        int cRowStart, int cColStart,
        int m, int k, int n,
        int aStride, int bStride, int cStride)
    {
        // Use i-k-j loop order for optimal cache usage
        for (int i = 0; i < m; i++)
        {
            int aRowOffset = (aRowStart + i) * aStride + aColStart;
            int cRowOffset = (cRowStart + i) * cStride + cColStart;

            for (int kk = 0; kk < k; kk++)
            {
                T aik = a[aRowOffset + kk];
                int bRowOffset = (bRowStart + kk) * bStride + bColStart;

                // Use SIMD-accelerated MultiplyAdd for the inner loop: c[j] = c[j] + aik * b[j]
                var cSpan = new Span<T>(c, cRowOffset, n);
                var bSpan = new ReadOnlySpan<T>(b, bRowOffset, n);
                _numOps.MultiplyAdd(cSpan, bSpan, aik, cSpan);
            }
        }
    }

    /// <summary>
    /// Multiplies this matrix by a vector.
    /// </summary>
    /// <param name="vector">The vector to multiply with.</param>
    /// <returns>A new vector containing the product.</returns>
    /// <exception cref="ArgumentException">Thrown when the number of columns in the matrix doesn't equal the length of the vector.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> When multiplying a matrix by a vector, the vector is treated as a column vector.
    /// The number of columns in the matrix must equal the length of the vector.
    /// The result will be a new vector with the same number of elements as the matrix has rows.
    /// Each element in the result is calculated by multiplying corresponding elements in a row of the matrix with the vector and summing them up.
    /// This operation is commonly used in machine learning to apply transformations to data points.</para>
    /// <para><b>Performance:</b> Uses vectorized dot product for each row (SIMD accelerated, 8-12x faster with AVX2).</para>
    /// </remarks>
    #if NETCOREAPP
    [MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    public virtual VectorBase<T> Multiply(Vector<T> vector)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (_cols != vector.Length)
            throw new ArgumentException("Number of columns in the matrix must equal the length of the vector.");

        var result = VA.RentUninitialized<T>(_rows);
        using var vecSpanLease = vector.Lease();
        var vecSpan = vecSpanLease.Span;

        // Use vectorized dot product for each row (SIMD accelerated)
        for (int i = 0; i < _rows; i++)
        {
            var rowSpan = _memory.Span.Slice(i * _cols, _cols);
            result[i] = _numOps.Dot(rowSpan, vecSpan);
        }

        return result;
    }

    /// <summary>
    /// Multiplies this matrix by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply with.</param>
    /// <returns>A new matrix containing the product.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Scalar multiplication means multiplying every element in the matrix by the same number (the scalar).
    /// The result is a new matrix of the same size where each element is the product of the corresponding element in the original matrix and the scalar value.
    /// This operation is useful for scaling data or adjusting the magnitude of values in a matrix.</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated operations (5-15x faster with AVX2).</para>
    /// </remarks>
    #if NETCOREAPP
    [MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    public virtual MatrixBase<T> Multiply(T scalar)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var result = CreateInstance(_rows, _cols);
        var dst = result.AsWritableSpanUnmarked();
        if (dst.Length >= ElementwiseParallelMinLength)
        {
            Memory<T> a = _memory, r = result._memory;
            CpuParallelSettings.ParallelForChunks(dst.Length, ElementwiseParallelGrain(dst.Length),
                (start, count) => _numOps.MultiplyScalar(a.Span.Slice(start, count), scalar, r.Span.Slice(start, count)));
            return result;
        }

        _numOps.MultiplyScalar(_memory.Span, scalar, dst);
        return result;
    }

    /// <summary>
    /// Element count from which the allocating elementwise operations (<see cref="Add"/>,
    /// <see cref="Subtract"/>, <see cref="Multiply(T)"/>) split across threads.
    /// </summary>
    /// <remarks>
    /// These operations are bound by memory bandwidth and, because the result is freshly allocated,
    /// by first-touch page faults on its pages; one core saturates neither. Measured on a 16-core
    /// Ryzen (double, allocate + add): 90K elements 81 → 45 µs, 250K 329 → 217 µs, 1M 1753 → 1083 µs.
    /// </remarks>
    private const int ElementwiseParallelMinLength = 1 << 16;

    /// <summary>
    /// Chunk size for the parallel elementwise path: about eight chunks, never below 32K elements or above 128K.
    /// </summary>
    /// <remarks>
    /// A fresh large result is written once, and the first write to each page faults it in: the OS zeroes the page on
    /// the faulting core, so the store that follows hits cache. Spreading those first touches over more cores is what
    /// the split buys. On a Threadripper 3990X (double, allocate + scale, 250K elements, one process per variant):
    /// 2 chunks 162 µs, 8 chunks 74.5 µs, 16 chunks 104 µs. The 32K floor keeps the 16-core Ryzen result that
    /// motivated the old two-chunk rule out of reach (16K-element chunks there: 493 µs vs 217 µs for two chunks).
    /// </remarks>
    private static int ElementwiseParallelGrain(int length) => Math.Min(1 << 17, Math.Max(1 << 15, length / 8));

    /// <summary>
    /// Multiplies this matrix by a scalar value in-place.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply with.</param>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated multiplication.</para>
    /// </remarks>
    public virtual void MultiplyInPlace(T scalar)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        MarkDirty();
#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        if (arr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                var dArr = Unsafe.As<T[], double[]>(ref arr);
                SimdKernels.MultiplyScalar((ReadOnlySpan<double>)dArr, Unsafe.As<T, double>(ref scalar), dArr);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                var fArr = Unsafe.As<T[], float[]>(ref arr);
                SimdKernels.MultiplyScalar((ReadOnlySpan<float>)fArr, Unsafe.As<T, float>(ref scalar), fArr);
                return;
            }
        }
#endif
        _numOps.MultiplyScalar(_memory.Span, scalar, _memory.Span);
    }

    /// <summary>
    /// Multiplies this matrix by a scalar value, storing the result in the destination span.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply with.</param>
    /// <param name="destination">The span to store the result in (must be at least rows*cols in size).</param>
    /// <exception cref="ArgumentException">Thrown when destination is too small.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated multiplication.</para>
    /// </remarks>
    public virtual void Multiply(T scalar, Span<T> destination)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (destination.Length < _rows * _cols)
            throw new ArgumentException("Destination span is too small", nameof(destination));

        _numOps.MultiplyScalar(_memory.Span, scalar, destination);
    }

    /// <summary>
    /// Creates a transposed version of this matrix.
    /// </summary>
    /// <returns>A new matrix that is the transpose of this matrix.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The transpose of a matrix is created by flipping the matrix over its diagonal.
    /// This means that rows become columns and columns become rows.
    /// For example, if you have a 2x3 matrix, its transpose will be a 3x2 matrix.
    /// The element at position [i,j] in the original matrix will be at position [j,i] in the transposed matrix.
    /// Transposing is commonly used in many mathematical operations and algorithms.</para>
    /// <para><b>Performance:</b> Uses cache-blocked algorithm with parallel execution for large matrices.
    /// Block size is tuned for L1 cache (32x32 blocks). Parallel execution provides 2-4x speedup on multi-core systems.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public virtual MatrixBase<T> Transpose()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var result = CreateInstance(_cols, _rows);
        var resultSpan = result._memory.Span;
        var srcSpan = _memory.Span;
        int rows = _rows;
        int cols = _cols;

#if NET5_0_OR_GREATER
        // AVX register-transpose kernel. Works on spans, so it also covers pooled results whose
        // rented array is longer than rows * cols (TryGetBackingArray rejects those).
        if (typeof(T) == typeof(double))
        {
            SimdTranspose.Transpose(
                MemoryMarshal.CreateReadOnlySpan(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan)), srcSpan.Length),
                MemoryMarshal.CreateSpan(ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(resultSpan)), resultSpan.Length),
                rows, cols);
            return result;
        }
        if (typeof(T) == typeof(float))
        {
            SimdTranspose.Transpose(
                MemoryMarshal.CreateReadOnlySpan(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan)), srcSpan.Length),
                MemoryMarshal.CreateSpan(ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(resultSpan)), resultSpan.Length),
                rows, cols);
            return result;
        }
#endif

        // For small matrices, use simple approach
        if (rows * cols < 4096)
        {
            for (int i = 0; i < rows; i++)
            {
                int srcOffset = i * cols;
                for (int j = 0; j < cols; j++)
                {
                    resultSpan[j * rows + i] = srcSpan[srcOffset + j];
                }
            }
            return result;
        }

        // For larger matrices, use cache-blocked transpose with parallel execution
        // Get backing arrays directly (no copy) for parallel processing.
        // Both result (freshly allocated) and source should always have backing arrays.
        if (!result.TryGetBackingArray(out var resultData) || !TryGetBackingArray(out var srcData))
        {
            // Fallback: span-based blocked transpose if backing arrays unavailable
            for (int i = 0; i < rows; i++)
            {
                int srcOffset = i * cols;
                for (int j = 0; j < cols; j++)
                {
                    resultSpan[j * rows + i] = srcSpan[srcOffset + j];
                }
            }
            return result;
        }

        const int BlockSize = 32;
        const int ParallelThreshold = 16384; // 128x128 or larger

        if (rows * cols >= ParallelThreshold)
        {
            // Calculate number of row blocks
            int numRowBlocks = (rows + BlockSize - 1) / BlockSize;

            // Parallel processing of row blocks
            AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numRowBlocks, (long)rows * cols, [MethodImpl(Hot)] (iiBlock) =>
            {
                int ii = iiBlock * BlockSize;
                int iEnd = Math.Min(ii + BlockSize, rows);

                for (int jj = 0; jj < cols; jj += BlockSize)
                {
                    int jEnd = Math.Min(jj + BlockSize, cols);

                    // Process block with loop unrolling for better performance
                    for (int i = ii; i < iEnd; i++)
                    {
                        int srcRowOffset = i * cols;
                        int j = jj;

                        // Process 4 elements at a time when possible
                        for (; j + 3 < jEnd; j += 4)
                        {
                            resultData[j * rows + i] = srcData[srcRowOffset + j];
                            resultData[(j + 1) * rows + i] = srcData[srcRowOffset + j + 1];
                            resultData[(j + 2) * rows + i] = srcData[srcRowOffset + j + 2];
                            resultData[(j + 3) * rows + i] = srcData[srcRowOffset + j + 3];
                        }

                        // Handle remaining elements
                        for (; j < jEnd; j++)
                        {
                            resultData[j * rows + i] = srcData[srcRowOffset + j];
                        }
                    }
                }
            });
        }
        else
        {
            // Sequential cache-blocked transpose for medium-sized matrices
            for (int ii = 0; ii < rows; ii += BlockSize)
            {
                int iEnd = Math.Min(ii + BlockSize, rows);
                for (int jj = 0; jj < cols; jj += BlockSize)
                {
                    int jEnd = Math.Min(jj + BlockSize, cols);

                    // Process block with loop unrolling
                    for (int i = ii; i < iEnd; i++)
                    {
                        int srcRowOffset = i * cols;
                        int j = jj;

                        // Process 4 elements at a time when possible
                        for (; j + 3 < jEnd; j += 4)
                        {
                            resultData[j * rows + i] = srcData[srcRowOffset + j];
                            resultData[(j + 1) * rows + i] = srcData[srcRowOffset + j + 1];
                            resultData[(j + 2) * rows + i] = srcData[srcRowOffset + j + 2];
                            resultData[(j + 3) * rows + i] = srcData[srcRowOffset + j + 3];
                        }

                        // Handle remaining elements
                        for (; j < jEnd; j++)
                        {
                            resultData[j * rows + i] = srcData[srcRowOffset + j];
                        }
                    }
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Transposes this matrix in-place (only valid for square matrices).
    /// </summary>
    /// <exception cref="InvalidOperationException">Thrown when the matrix is not square.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This swaps rows and columns without creating a new matrix.
    /// Only works for square matrices (same number of rows and columns).</para>
    /// <para><b>Performance:</b> Zero-allocation transpose with parallel execution for large matrices.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public virtual void TransposeInPlace()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (_rows != _cols)
            throw new InvalidOperationException("In-place transpose is only valid for square matrices.");

        MarkDirty();
        int n = _rows;
        var span = _memory.Span;

        // For small matrices, use simple approach
        if (n * n < 4096)
        {
            for (int i = 0; i < n; i++)
            {
                for (int j = i + 1; j < n; j++)
                {
                    int idx1 = i * n + j;
                    int idx2 = j * n + i;
                    (span[idx1], span[idx2]) = (span[idx2], span[idx1]);
                }
            }
            return;
        }

        // For larger matrices, use cache-blocked transpose with parallel execution
        // Get backing array directly — must be the actual backing array to mutate in-place.
        if (!TryGetBackingArray(out var data))
        {
            // Fallback: span-based in-place transpose
            for (int i = 0; i < n; i++)
            {
                for (int j = i + 1; j < n; j++)
                {
                    int idx1 = i * n + j;
                    int idx2 = j * n + i;
                    (span[idx1], span[idx2]) = (span[idx2], span[idx1]);
                }
            }
            return;
        }

        const int BlockSize = 32;
        const int ParallelThreshold = 16384;

        if (n * n >= ParallelThreshold)
        {
            int numBlocks = (n + BlockSize - 1) / BlockSize;

            // Process diagonal and upper-triangular blocks in parallel
            AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, numBlocks, (long)n * n, [MethodImpl(Hot)] (iiBlock) =>
            {
                int ii = iiBlock * BlockSize;
                int iEnd = Math.Min(ii + BlockSize, n);

                // Diagonal block - swap within block
                for (int i = ii; i < iEnd; i++)
                {
                    for (int j = i + 1; j < iEnd; j++)
                    {
                        int idx1 = i * n + j;
                        int idx2 = j * n + i;
                        (data[idx1], data[idx2]) = (data[idx2], data[idx1]);
                    }
                }

                // Off-diagonal blocks
                for (int jjBlock = iiBlock + 1; jjBlock < numBlocks; jjBlock++)
                {
                    int jj = jjBlock * BlockSize;
                    int jEnd = Math.Min(jj + BlockSize, n);

                    for (int i = ii; i < iEnd; i++)
                    {
                        for (int j = jj; j < jEnd; j++)
                        {
                            int idx1 = i * n + j;
                            int idx2 = j * n + i;
                            (data[idx1], data[idx2]) = (data[idx2], data[idx1]);
                        }
                    }
                }
            });
        }
        else
        {
            // Sequential cache-blocked transpose
            for (int ii = 0; ii < n; ii += BlockSize)
            {
                int iEnd = Math.Min(ii + BlockSize, n);

                // Diagonal block
                for (int i = ii; i < iEnd; i++)
                {
                    for (int j = i + 1; j < iEnd; j++)
                    {
                        int idx1 = i * n + j;
                        int idx2 = j * n + i;
                        (data[idx1], data[idx2]) = (data[idx2], data[idx1]);
                    }
                }

                // Off-diagonal blocks
                for (int jj = ii + BlockSize; jj < n; jj += BlockSize)
                {
                    int jEnd = Math.Min(jj + BlockSize, n);

                    for (int i = ii; i < iEnd; i++)
                    {
                        for (int j = jj; j < jEnd; j++)
                        {
                            int idx1 = i * n + j;
                            int idx2 = j * n + i;
                            (data[idx1], data[idx2]) = (data[idx2], data[idx1]);
                        }
                    }
                }
            }
        }
    }

    /// <summary>
    /// Creates a deep copy of this matrix.
    /// </summary>
    /// <returns>A new matrix with the same values as this matrix.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a completely new matrix with the same values as the original.
    /// Changes made to the copy won't affect the original matrix, and vice versa.
    /// This is useful when you need to preserve the original matrix while performing operations that would modify it.</para>
    /// <para><b>Performance:</b> Uses vectorized Copy operation for the entire matrix (5-10x faster than element-by-element loops).</para>
    /// </remarks>
    public virtual MatrixBase<T> Clone()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var result = CreateInstance(_rows, _cols);
        // Use vectorized Copy operation to copy entire matrix at once
        _numOps.Copy(_memory.Span, result.AsWritableSpanUnmarked());

        return result;
    }

    /// <summary>
    /// Creates a new instance of a matrix with the specified dimensions.
    /// </summary>
    /// <param name="rows">The number of rows for the new matrix.</param>
    /// <param name="cols">The number of columns for the new matrix.</param>
    /// <returns>A new matrix instance.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is an abstract method that must be implemented by derived classes.
    /// It's used internally to create new matrices of the appropriate type during operations.
    /// You typically won't need to call this method directly.</para>
    /// </remarks>
    protected abstract MatrixBase<T> CreateInstance(int rows, int cols);

    /// <summary>
    /// Validates that the provided row and column indices are within the bounds of the matrix.
    /// </summary>
    /// <param name="row">The row index to validate.</param>
    /// <param name="col">The column index to validate.</param>
    /// <exception cref="IndexOutOfRangeException">Thrown when either index is outside the matrix bounds.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This helper method checks if the row and column indices are valid for this matrix.
    /// Valid indices must be non-negative and less than the number of rows or columns in the matrix.
    /// This method is used internally to prevent accessing elements outside the matrix boundaries.</para>
    /// </remarks>
    protected void ValidateIndices(int row, int col)
    {
        if (row < 0 || row >= _rows || col < 0 || col >= _cols)
            throw new IndexOutOfRangeException("Invalid matrix indices.");
    }

    /// <summary>
    /// Gets a read-only span over the internal matrix data.
    /// </summary>
    /// <returns>A read-only span view of the matrix data (row-major order).</returns>
    /// <remarks>
    /// <para><b>Phase B: US-GPU-003 - Zero-Copy Operations</b></para>
    /// <para>
    /// This method provides direct access to the underlying storage without copying.
    /// The matrix is stored in row-major order: [row0col0, row0col1, ..., row0colN-1, row1col0, ...]
    /// </para>
    /// <para><b>For Beginners:</b> A span is a view over memory that doesn't copy the data.
    /// This is much faster than copying the entire matrix into a new array, especially for large matrices.
    /// Use this when you need to pass matrix data to GPU or other operations that can work with spans.</para>
    /// </remarks>
    internal ReadOnlySpan<T> AsSpan()
    {
        // Issues #561 / #562: a Matrix returned by IEngine.MatrixMultiply on
        // the GPU may be backed by a HostSync-registered
        // array — its GPU buffer is still resident and the host array is
        // empty until first read. Materialize before exposing the span so
        // callers don't see zeros. Mirrors VectorBase.AsSpan's trigger.
        // Raw access: from here nothing guarantees this matrix outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the matrix alive instead.
        ResultOwner?.MarkEscaped();
        return AsSpanUnmarked();
    }

    /// <summary>
    /// <see cref="AsSpan"/> without the escape mark, for callers that keep this matrix alive for as long as they use
    /// the span (leases, and members of this type).
    /// </summary>
    internal ReadOnlySpan<T> AsSpanUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        SyncHostFromDevice();
        return _memory.Span;
    }

    /// <summary>
    /// A read-only view of this object's data that keeps the object alive until the lease is disposed. Use it instead
    /// of <see cref="AsSpan"/> whenever the object could otherwise become unreachable while the span is in use (a
    /// temporary result, or a local whose last use is the span); see <see cref="ReadLease{T}"/>.
    /// </summary>
    internal ReadLease<T> Lease() => new(this, AsSpanUnmarked());

    /// <summary>The writable form of <see cref="Lease"/>.</summary>
    internal WriteLease<T> LeaseWritable() => new(this, AsWritableSpanUnmarked());

    /// <summary>The backing array with this matrix kept alive until the lease is disposed. See <see cref="ArrayLease{T}"/>.</summary>
    internal ArrayLease<T> LeaseArray() => new(this, GetDataArrayUnmarked());

    /// <summary>
    /// Copies this matrix's elements into <paramref name="destination"/>, which must hold at least as many elements.
    /// </summary>
    /// <remarks>
    /// The public way to read the data out. Direct views of the backing storage are internal: large results' storage
    /// is reused once the matrix is collected, so a view that outlived it would read another result's data.
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when <paramref name="destination"/> is too short.</exception>
    public void CopyTo(Span<T> destination)
    {
        var source = AsSpanUnmarked();
        if (destination.Length < source.Length)
            throw new ArgumentException($"Destination holds {destination.Length} elements; {source.Length} are needed.", nameof(destination));
        source.CopyTo(destination);
    }

    /// <summary>
    /// Gets a writable span over the internal matrix data.
    /// </summary>
    /// <returns>A writable span view of the matrix data (row-major order).</returns>
    /// <remarks>
    /// <para><b>Phase B: US-GPU-003 - Zero-Copy Operations</b></para>
    /// <para>
    /// Internal use only. Provides direct write access to underlying storage.
    /// Used by GpuEngine to write results directly without intermediate copying.
    /// </para>
    /// </remarks>
    internal Span<T> AsWritableSpan()
    {
        // See AsSpan() — a writable view must observe materialized data too,
        // otherwise an "x[i] += y" pattern would read 0 and overwrite the
        // not-yet-downloaded GPU result.
        // Raw access: from here nothing guarantees this matrix outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the matrix alive instead.
        ResultOwner?.MarkEscaped();
        return AsWritableSpanUnmarked();
    }

    /// <summary><see cref="AsWritableSpan"/> without the escape mark; see <see cref="AsSpanUnmarked"/>.</summary>
    internal Span<T> AsWritableSpanUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        SyncHostFromDevice();
        MarkDirty();
        return _memory.Span;
    }

    /// <summary>
    /// Gets a read-only memory view of the matrix's data without copying.
    /// </summary>
    /// <returns>A read-only memory over the matrix's elements in row-major order.</returns>
    /// <remarks>
    /// <para><b>Issue #693: Memory&lt;T&gt; Migration</b></para>
    /// <para>
    /// This method provides access to the underlying Memory&lt;T&gt; backing store.
    /// Unlike Span&lt;T&gt;, Memory&lt;T&gt; can be stored in fields and passed across async boundaries.
    /// </para>
    /// <para><b>For Beginners:</b> This gives you access to the matrix's data in a format
    /// that can be stored and passed around, unlike Span which must be used immediately.</para>
    /// </remarks>
    internal ReadOnlyMemory<T> AsMemory()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Memory is held + read later, so we have to materialize NOW; we
        // can't observe the read point of a stored Memory<T>.
        // Raw access: from here nothing guarantees this matrix outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the matrix alive instead.
        ResultOwner?.MarkEscaped();
        SyncHostFromDevice();
        return _memory;
    }

    /// <summary>
    /// Gets a writable memory view of the matrix's data without copying.
    /// </summary>
    /// <returns>A writable memory over the matrix's elements.</returns>
    /// <remarks>
    /// <para><b>Issue #693: Memory&lt;T&gt; Migration</b></para>
    /// <para>
    /// This method provides direct writable access to the underlying Memory&lt;T&gt; backing store.
    /// </para>
    /// <para><b>Warning:</b> Use with caution - modifications affect the matrix directly.</para>
    /// </remarks>
    internal Memory<T> AsWritableMemory()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Raw access: from here nothing guarantees this matrix outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the matrix alive instead.
        ResultOwner?.MarkEscaped();
        SyncHostFromDevice();
        MarkDirty();
        return _memory;
    }

    /// <summary>
    /// Returns a string representation of the matrix.
    /// </summary>
    /// <returns>A string showing the matrix elements arranged in rows and columns.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method creates a text representation of the matrix,
    /// with each row on a new line and elements within a row separated by spaces.
    /// This is useful for displaying the matrix contents in a readable format,
    /// for example when debugging or logging.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public override string ToString()
    {
        var sb = new StringBuilder();
        for (int i = 0; i < _rows; i++)
        {
            for (int j = 0; j < _cols; j++)
            {
                sb.Append(this[i, j]?.ToString()).Append(" ");
            }
            sb.AppendLine();
        }

        return sb.ToString();
    }
}
