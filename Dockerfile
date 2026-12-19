FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HELIX_HOME=/data/helix

WORKDIR /workspace

COPY helix ./helix

VOLUME ["/data/helix"]

ENTRYPOINT ["python", "-m", "helix"]
CMD ["chat"]
