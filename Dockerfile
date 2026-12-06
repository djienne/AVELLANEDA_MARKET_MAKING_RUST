# syntax=docker/dockerfile:1
# Runtime image of `avmm` (paper only: it holds no keys and sends no orders).
# Unit checks run during the build; the checks that need the hub archive run through
# compose.research.yml (`dev test --release`).
FROM rust:1.92-bookworm AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY src src
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    cargo test --release --locked --lib && cargo build --release --locked && cp target/release/avmm /avmm

FROM debian:bookworm-slim
COPY --from=build /avmm /usr/local/bin/avmm
USER 10001
ENTRYPOINT ["avmm"]
