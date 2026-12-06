#!/usr/bin/env bash
set -e

# Resolve project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

JAR_FILE="$PROJECT_ROOT/mastermind.jar"

if [ ! -f "$JAR_FILE" ]; then
    echo "Building $JAR_FILE..."
    "$PROJECT_ROOT/build.sh" -DskipTests
fi

exec java -cp "$JAR_FILE" be.atbash.ai.mastermind.cli.TrainCliKt "$@"
