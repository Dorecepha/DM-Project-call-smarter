#!/usr/bin/env sh
# Forwards all arguments to the runnable jar. Paths you pass are resolved against YOUR
# current directory, not this script's directory.
# Build first: ./mvnw -q package   (the submission zip ships the jar next to this script)
DIR="$(cd "$(dirname "$0")" && pwd)"
JAR="$DIR/bankmining.jar"
[ -f "$JAR" ] || JAR="$DIR/target/bankmining.jar"
if [ ! -f "$JAR" ]; then
  echo "Jar not found in $DIR or $DIR/target - build it first with: (cd \"$DIR\" && ./mvnw -q package)" >&2
  exit 1
fi
exec java -jar "$JAR" "$@"
