FROM python:3.11.14-slim-bookworm AS python
FROM node:24.13.0-bookworm-slim AS node
FROM ghcr.io/astral-sh/uv:0.9.22 AS uv
FROM pgvector/pgvector:0.8.2-pg16-bookworm

COPY --from=python /usr/local/ /usr/local/
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules/ /usr/local/lib/node_modules/
COPY --from=uv /uv /usr/local/bin/uv
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates curl git espeak-ng \
        libgl1 libglib2.0-0 fonts-dejavu-core fonts-noto-core libsndfile1; \
    rm -rf /var/lib/apt/lists/*; \
    ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm; \
    curl -fsSL -o /tmp/gitleaks.tar.gz https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz; \
    echo '551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb  /tmp/gitleaks.tar.gz' | sha256sum -c -; \
    tar -xzf /tmp/gitleaks.tar.gz -C /usr/local/bin gitleaks; \
    rm /tmp/gitleaks.tar.gz; \
    curl -fsSL -o /usr/local/bin/osv-scanner https://github.com/google/osv-scanner/releases/download/v2.7.0/osv-scanner_linux_amd64; \
    echo '160c6253e2922e9e0a6a9771c5c4c40a4b3c6090b34a3cdd5e80c96cc2e4218b  /usr/local/bin/osv-scanner' | sha256sum -c -; \
    chmod 755 /usr/local/bin/osv-scanner; \
    UV_TOOL_DIR=/opt/uv-tools UV_TOOL_BIN_DIR=/usr/local/bin \
        uv --no-cache tool install --python /usr/local/bin/python3.11 semgrep==1.182.1; \
    install -d -o postgres -g postgres /state/proof /state/proof/evidence /state/proof/home; \
    ln -s /state/proof /proof; \
    ln -s /state/proof/evidence /evidence

COPY container /usr/local/bin/linux-proof
ENV HOME=/proof/home
USER postgres
ENTRYPOINT ["bash", "/usr/local/bin/linux-proof"]
