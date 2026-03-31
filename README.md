# Aevum

A high-performance vector database written in Rust.

## Features

- **HNSW Index**: Hierarchical Navigable Small World graph for approximate nearest neighbor search
- **Multiple Distance Metrics**: Euclidean, Cosine, Inner Product
- **In-Memory Storage**: Fast vector storage with trait-based abstraction

## Project Structure

```
aevum/          # Core library
aevum-server/   # Server binary (planned)
```

## Build

```bash
cargo build --workspace
```

## Test

```bash
cargo test --workspace
```

## Status

Early development — core types and index skeleton are in place. HNSW algorithm implementation is in progress.
