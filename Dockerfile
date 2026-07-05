FROM ghcr.io/sdiehl/docker-mlir-cuda:mlir20-cuda-ubuntu24.04

RUN apt-get remove -y python3-numpy && \
    pip3 install \
        pandas \
        matplotlib \
        cuda-python \
        gymnasium \
        stable-baselines3[extra] \
        sb3-contrib \
        ipykernel \
        colorlog \
        tensorflow \
        torch \
        xxhash \
        tabulate \
    --break-system-packages

RUN apt-get update && apt install -y sqlite3

WORKDIR /workspace
CMD ["/bin/bash"]