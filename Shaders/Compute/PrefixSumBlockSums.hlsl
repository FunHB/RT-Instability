cbuffer Config : register(b0)
{
    int n;
    uint2 gridSize;
    uint padding;
    float2 gravity;
};

RWStructuredBuffer<uint> BlockSums : register(u0);
RWStructuredBuffer<uint> BlockOffsets : register(u1);

groupshared uint WaveTotals[8];
groupshared uint WaveOffsets[8];

[numthreads(128, 1, 1)]
void main(uint3 groupThreadID : SV_GroupThreadID)
{
    uint localIndex = groupThreadID.x;
    uint numberOfCells = gridSize.x * gridSize.y;
    uint numberOfBlocks = (numberOfCells + 127) / 128;

    uint value = localIndex < numberOfBlocks
        ? BlockSums[localIndex]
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

    if (localIndex < numberOfBlocks)
    {
        BlockOffsets[localIndex] = WaveOffsets[waveIndex] + wavePrefix;
    }
}
