#!/usr/bin/env bash
set -e

# Resolve project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# Build shaded single JAR and copy it to the project root
mvn clean package -DskipTests "$@"
cp "$PROJECT_ROOT/target/mastermind.jar" "$PROJECT_ROOT/mastermind.jar"
echo "Created $PROJECT_ROOT/mastermind.jar"
