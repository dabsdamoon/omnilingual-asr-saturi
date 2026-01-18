#!/bin/bash
set -e

# Install NVM
echo "Installing NVM..."
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.39.7/install.sh | bash

# Load NVM
export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"  # This loads nvm

# Install Node.js 22 (as per search results stating 22 is needed, or just use 'node' for latest)
echo "Installing Node.js..."
nvm install 22
nvm use 22
nvm alias default 22

# Check versions
node -v
npm -v

# Install OpenAI Codex CLI
echo "Installing @openai/codex..."
npm install -g @openai/codex

echo "Installation complete! Please restart your terminal or source ~/.bashrc to use 'codex'."
