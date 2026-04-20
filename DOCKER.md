# Docker Guide for IoT IDS

## What is Docker?

Docker packages your entire application + all dependencies into a single "container" that runs consistently on any machine (Windows, Mac, Linux, cloud servers, etc.).

### Without Docker
```
❌ "It works on my machine"
❌ Manual pip install for each user
❌ Python version conflicts
❌ System dependencies issues
```

### With Docker
```
✅ One command to run: docker run ...
✅ Works everywhere: laptop → server → cloud
✅ No installation needed by end users
✅ Reproducible environment
```

---

## Quick Start (30 seconds)

### Pull and Run from Docker Hub
```bash
docker run -p 8000:8000 juleboost/iot-ids:latest
```

Then open your browser:
```
http://localhost:8000
```

That's it! ✅

---

## Building & Pushing Your Image

### 1. Build Locally
```bash
# Build the image
docker build -t iot-ids:latest .

# This reads the Dockerfile and installs all dependencies
# Creates a "frozen" image on your computer
```

### 2. Tag for Docker Hub
```bash
docker tag iot-ids:latest juleboost/iot-ids:latest
```

### 3. Login to Docker Hub
```bash
docker login
# Enter your Docker Hub username and password
```

### 4. Push to Docker Hub
```bash
docker push juleboost/iot-ids:latest
```

Now anyone can run:
```bash
docker run -p 8000:8000 juleboost/iot-ids:latest
```

---

## Understanding the Dockerfile

```dockerfile
FROM python:3.11-slim
```
- Base image: slim Python 3.11 (smaller than full image)

```dockerfile
WORKDIR /app
```
- Create and enter `/app` directory inside container

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```
- Copy dependency list
- Install all packages

```dockerfile
COPY . .
```
- Copy entire project into `/app`

```dockerfile
EXPOSE 8000
```
- Document that app uses port 8000

```dockerfile
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1
```
- Check if app is healthy every 30 seconds

```dockerfile
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
- Default command to run when container starts

---

## Common Docker Commands

### Building
```bash
docker build -t iot-ids:latest .            # Build image
docker build -t iot-ids:v1.0 --no-cache .  # Rebuild from scratch (ignore cache)
```

### Viewing Images
```bash
docker images                    # List all images
docker images | grep iot-ids    # Find iot-ids images
docker rmi iot-ids:latest       # Delete image
```

### Running Containers
```bash
docker run -p 8000:8000 iot-ids:latest          # Run in foreground
docker run -d -p 8000:8000 iot-ids:latest       # Run in background (-d = detached)
docker run --name my-ids -p 8000:8000 iot-ids   # Name the container
```

### Managing Containers
```bash
docker ps                          # List running containers
docker ps -a                       # List all containers (including stopped)
docker logs <container-id>         # View logs
docker logs -f <container-id>      # Follow logs (tail -f)
docker stop <container-id>         # Stop a running container
docker start <container-id>        # Restart a stopped container
docker rm <container-id>           # Delete a container
```

### Testing
```bash
docker exec -it <container-id> bash          # Open bash in running container
docker run --rm iot-ids:latest curl /health # Run single command and delete
```

---

## Image Size Optimization

**Current image size: ~3GB (includes all ML models and data)**

To optimize further:
- Use `python:3.11-alpine` (90MB base, but sometimes lacks binary packages)
- Multi-stage builds (build dependencies, then copy to minimal image)
- Remove large model files - train on-the-fly instead of bundling
- Use `.dockerignore` to exclude datasets, notebooks, and unnecessary files

For production, aim for ~500MB by:
- Not including training data in the image
- Downloading models at runtime instead of bundling
- Using smaller base images

---

## Troubleshooting

### Port already in use
```bash
# Error: bind: address already in use
docker run -p 8001:8000 iot-ids:latest  # Use different host port
```

### Container exits immediately
```bash
docker logs <container-id>  # Check error message
docker run -it iot-ids:latest bash  # Interactive shell to debug
```

### Out of disk space
```bash
docker system prune         # Clean unused images/containers
docker image prune           # Clean unused images
```

---

## References

- **Docker Docs:** https://docs.docker.com/
- **Docker Hub:** https://hub.docker.com/
- **Dockerfile Reference:** https://docs.docker.com/engine/reference/builder/

---

**Summary:** Dockerfile = recipe | Docker Image = baked cake | `docker run` = eat it 🍰
