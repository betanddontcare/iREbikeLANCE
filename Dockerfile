# The whole application in one image: docker compose up, then http://localhost:5000

FROM node:20-slim AS page
WORKDIR /page
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app/backend
COPY backend/requirements.txt ./
# PyTorch without the libraries for graphics cards, which the small networks used here do not need
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY backend ./
COPY --from=page /page/build /app/frontend/build
# The first simulation compiles the engine; done here, it also checks that the image works
RUN python -m simulator example > /tmp/example.json && python -m simulator --repeats 1 run /tmp/example.json
ENV IREBIKE_HOST=0.0.0.0
EXPOSE 5000
CMD ["python", "app.py"]
