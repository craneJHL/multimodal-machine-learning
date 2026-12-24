set -eu
mkdir -p dist
cp index.html dist/
./node_modules/.bin/esbuild app.tsx --bundle --minify --outfile=dist/app.js
./node_modules/.bin/tailwindcss -i style.css --content app.tsx -o dist/style.css --minify
