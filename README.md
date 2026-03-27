# TinyML for STG25-26

Comparison of TensorFlow Lite Micro and Edge Impulse for \[\], using Docker for reproducibility.

## Structure
- `docker/tflm/` — TF Lite Micro environment
- `docker/edgeimpulse/` — Edge Impulse environment
- `data/` — datasets (not tracked in git)
- `models/` — trained model outputs (not tracked in git)
- `benchmarks/` — benchmark results

## Setup
Clone the repo and build both containers:
\`\`\`bash
git clone https://github.com/yourusername/tinyml-automotive.git
cd tinyml-automotive
docker-compose build
\`\`\`

## Run
\`\`\`bash
docker-compose run tflm bash
docker-compose run edgeimpulse bash
\`\`\`
