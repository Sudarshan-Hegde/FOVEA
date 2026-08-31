default:
    @echo "FOVEA commands"

build:
    cargo build --workspace --release

test:
    cargo test --workspace

check:
    cargo check --workspace
