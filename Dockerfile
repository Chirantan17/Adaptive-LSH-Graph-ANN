FROM ubuntu:24.04 AS builder
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git libomp-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN mkdir -p third_party && git clone --depth 1 https://github.com/nmslib/hnswlib.git third_party/hnswlib
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src
RUN cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /workspace/build/ /app/bin/
COPY scripts/ ./scripts/
COPY results/ ./results/
ENTRYPOINT ["/bin/bash"]
