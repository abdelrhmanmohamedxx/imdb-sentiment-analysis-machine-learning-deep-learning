# A small Python image; the application and notebooks live in /app.
FROM python:3.11-slim

WORKDIR /app

# Install dependencies first so Docker can cache this layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8888

# Supply JUPYTER_TOKEN when starting the container; never bake secrets into the image.
CMD ["sh", "-c", "test -n \"$JUPYTER_TOKEN\" || { echo 'Set JUPYTER_TOKEN to a non-empty secret'; exit 1; }; exec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.token=\"$JUPYTER_TOKEN\""]
