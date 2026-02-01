# Docker Setup Instructions

## Building the Docker Image

### Basic Build

```bash
docker build -t credit-default-api:latest .
```

### Build with specific tag

```bash
docker build -t credit-default-api:v1.0.0 .
```

### Build with build arguments (if needed)

```bash
docker build --build-arg PYTHON_VERSION=3.9 -t credit-default-api:latest .
```

## Running the Container

### Basic Run

```bash
docker run -d -p 8000:8000 --name credit-api credit-default-api:latest
```

### Run with volume mounts (for development)

```bash
docker run -d -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/src:/app/src \
  --name credit-api credit-default-api:latest
```

### Run with environment variables

```bash
docker run -d -p 8000:8000 \
  -e LOG_LEVEL=INFO \
  -e MODEL_PATH=/app/models/model.pkl \
  --name credit-api credit-default-api:latest
```

### Run with custom memory/CPU limits

```bash
docker run -d -p 8000:8000 \
  --memory="1g" \
  --cpus="1.0" \
  --name credit-api credit-default-api:latest
```

## Testing the API

### Check if container is running

```bash
docker ps
```

### View logs

```bash
docker logs credit-api
docker logs -f credit-api  # follow logs
```

### Test health endpoint

```bash
curl http://localhost:8000/health
```

### Test prediction endpoint

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_0": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0
  }'
```

### Access interactive API docs

Open in browser: http://localhost:8000/docs

## Container Management

### Stop container

```bash
docker stop credit-api
```

### Start container

```bash
docker start credit-api
```

### Restart container

```bash
docker restart credit-api
```

### Remove container

```bash
docker rm credit-api
docker rm -f credit-api  # force remove
```

### Remove image

```bash
docker rmi credit-default-api:latest
```

### Execute command in running container

```bash
docker exec -it credit-api bash
docker exec credit-api python --version
```

## Docker Compose (Optional)

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  api:
    build: .
    image: credit-default-api:latest
    container_name: credit-api
    ports:
      - "8000:8000"
    volumes:
      - ./models:/app/models
    environment:
      - LOG_LEVEL=INFO
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s
```

### Run with Docker Compose

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down

# Rebuild and restart
docker-compose up -d --build
```

## Pushing to Registry

### Tag image

```bash
docker tag credit-default-api:latest yourusername/credit-default-api:latest
docker tag credit-default-api:latest yourusername/credit-default-api:v1.0.0
```

### Login to Docker Hub

```bash
docker login
```

### Push image

```bash
docker push yourusername/credit-default-api:latest
docker push yourusername/credit-default-api:v1.0.0
```

### Pull image

```bash
docker pull yourusername/credit-default-api:latest
```

## Production Deployment

### AWS ECR

```bash
# Login to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

# Tag image
docker tag credit-default-api:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/credit-default-api:latest

# Push to ECR
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/credit-default-api:latest
```

### Google Container Registry

```bash
# Tag image
docker tag credit-default-api:latest gcr.io/<project-id>/credit-default-api:latest

# Push to GCR
docker push gcr.io/<project-id>/credit-default-api:latest
```

## Troubleshooting

### Container won't start

```bash
# Check logs
docker logs credit-api

# Check if port is already in use
netstat -ano | findstr :8000  # Windows
lsof -i :8000                 # Linux/Mac
```

### Model file not found

Make sure the model file exists in the `models/` directory before building the image, or mount it as a volume.

### Permission issues

```bash
# Run with root user (not recommended for production)
docker run --user root -p 8000:8000 credit-default-api:latest
```

### Out of memory

```bash
# Increase memory limit
docker run -d -p 8000:8000 --memory="2g" credit-default-api:latest
```

## Security Best Practices

1. **Don't run as root**: The Dockerfile already creates a non-root user
2. **Use specific tags**: Avoid using `latest` in production
3. **Scan for vulnerabilities**:
   ```bash
   docker scan credit-default-api:latest
   ```
4. **Use secrets for sensitive data**:
   ```bash
   docker run -d -p 8000:8000 --secret my-secret credit-default-api:latest
   ```
5. **Keep base images updated**: Regularly rebuild with updated base images

## Performance Optimization

1. **Multi-stage builds**: Already implemented in Dockerfile
2. **Layer caching**: Order Dockerfile commands from least to most frequently changing
3. **Minimize image size**:
   ```bash
   # Check image size
   docker images credit-default-api
   
   # Use dive to analyze layers
   dive credit-default-api:latest
   ```
4. **Use .dockerignore**: Already configured to exclude unnecessary files
