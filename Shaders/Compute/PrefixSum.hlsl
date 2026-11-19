cbuffer Config : register(b0)
{
    int n;
    uint2 gridSize;
    uint padding;
    float2 gravity;
};

RWStructuredBuffer<uint> CellCounts : register(u0);
RWStructuredBuffer<uint> CellOffsets : register(u1);
RWStructuredBuffer<uint> BlockSums : register(u2);

groupshared uint WaveTotals[8];
groupshared uint WaveOffsets[8];

[numthreads(128, 1, 1)]
void main(
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID)
{
    uint localIndex = groupThreadID.x;
    uint globalIndex = dispatchThreadID.x;
    uint numberOfCells = gridSize.x * gridSize.y;

    uint value = globalIndex < numberOfCells
        ? CellCounts[globalIndex]
        : 0;

    uint laneIndex = WaveGetLaneIndex();
    uint laneCount = WaveGetLaneCount();
    uint waveIndex = localIndex / laneCount;
    uint waveCount = (128 + laneCount - 1) / laneCount;

    uint wavePrefix = WavePrefixSum(value);
    uint waveTotal = WaveActiveSum(value);

    if (laneIndex == laneCount - 1)
    {
        WaveTotals[waveIndex] = waveTotal;
    }

    GroupMemoryBarrierWithGroupSync();

    // The first wave scans the totals produced by all waves.
    if (waveIndex == 0)
    {
        uint valueForWaveScan = laneIndex < waveCount
            ? WaveTotals[laneIndex]
            : 0;

        uint waveOffset = WavePrefixSum(valueForWaveScan);

        if (laneIndex < waveCount)
        {
            WaveOffsets[laneIndex] = waveOffset;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint exclusivePrefix = WaveOffsets[waveIndex] + wavePrefix;

    if (globalIndex < numberOfCells)
    {
        CellOffsets[globalIndex] = exclusivePrefix;
    }

    if (localIndex == 0)
    {
        uint blockTotal = 0;

        for (uint i = 0; i < waveCount; ++i)
        {
            blockTotal += WaveTotals[i];
        }

        BlockSums[groupID.x] = blockTotal;
    }
}
