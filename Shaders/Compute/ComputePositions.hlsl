struct Particle {
    float mass;
    float2 position;
    float2 velocity;
    float2 force;
    uint id;
    float sigma;
    float epsilon;
};

struct TimeData {
    uint frame;
    float dt;
};

cbuffer Config : register(b0) {
    int n;
    uint2 gridSize;
    uint padding;
    float2 gravity;
}

cbuffer Boundaries : register(b1) {
    float4 bounds; // x=minX, y=maxX, z=minY, w=maxY
}

#define DesiredEnergy 60 * n 

RWStructuredBuffer<Particle> Particles : register(u0);

StructuredBuffer<TimeData> Time : register(t0);

StructuredBuffer<float> Energy : register(t1);

void ApplyPeriodicBoundary(inout Particle self) {
    float width = bounds.y - bounds.x;
    self.position.x = bounds.x + fmod(self.position.x - bounds.x + width, width);
}

bool IsOutOfBounds(float2 position, float margin) {
    return (position.x < bounds.x + margin || position.x > bounds.y - margin || position.y < bounds.z + margin || position.y > bounds.w - margin);
}

[numthreads(128, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID) {
    uint Index = dispatchThreadID.x;

    if (Index >= (uint)n) return;

    Particle self = Particles[Index];
    TimeData timeData = Time[0];

    if (IsOutOfBounds(self.position, -1)) {
        return;
    }

    self.position += timeData.dt * self.velocity;

    ApplyPeriodicBoundary(self);

    // if (Time[0].frame % 1000 == 0) {
    //     float totalEnergy = Energy[0];
    //     Particles[Index].velocity *= sqrt(DesiredEnergy / max(totalEnergy, 1e-20));
    // }

    Particles[Index] = self;
}
