FROM node:18-slim

RUN apt-get update && apt-get install -y \
    python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN npm install -g edge-impulse-cli

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt --break-system-packages