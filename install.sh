#!/bin/bash
# Stocker Installation Script
# AI-Powered Stock Picker for Linux

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}"
echo "╔═══════════════════════════════════════════════════════════════════╗"
echo "║                                                                   ║"
echo "║   ███████╗████████╗ ██████╗  ██████╗██╗  ██╗███████╗██████╗      ║"
echo "║   ██╔════╝╚══██╔══╝██╔═══██╗██╔════╝██║ ██╔╝██╔════╝██╔══██╗     ║"
echo "║   ███████╗   ██║   ██║   ██║██║     █████╔╝ █████╗  ██████╔╝     ║"
echo "║   ╚════██║   ██║   ██║   ██║██║     ██╔═██╗ ██╔══╝  ██╔══██╗     ║"
echo "║   ███████║   ██║   ╚██████╔╝╚██████╗██║  ██╗███████╗██║  ██║     ║"
echo "║   ╚══════╝   ╚═╝    ╚═════╝  ╚═════╝╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝     ║"
echo "║                                                                   ║"
echo "║            AI-Powered Stock Picker for Linux                      ║"
echo "║                                                                   ║"
echo "╚═══════════════════════════════════════════════════════════════════╝"
echo -e "${NC}"

# Check Python version
echo -e "${YELLOW}Checking Python version...${NC}"
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d. -f1)
    PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d. -f2)
    
    if [ "$PYTHON_MAJOR" -ge 3 ] && [ "$PYTHON_MINOR" -ge 10 ]; then
        echo -e "${GREEN}✓ Python $PYTHON_VERSION found${NC}"
    else
        echo -e "${RED}✗ Python 3.10+ required (found $PYTHON_VERSION)${NC}"
        exit 1
    fi
else
    echo -e "${RED}✗ Python 3 not found. Please install Python 3.10+${NC}"
    exit 1
fi

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Check for virtual environment
VENV_DIR="$SCRIPT_DIR/.venv"

create_venv() {
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    python3 -m venv "$VENV_DIR"
    echo -e "${GREEN}✓ Virtual environment created${NC}"
}

if [ -d "$VENV_DIR" ]; then
    echo -e "${YELLOW}Virtual environment exists. Recreate? (y/N)${NC}"
    read -r response
    if [[ "$response" =~ ^[Yy]$ ]]; then
        rm -rf "$VENV_DIR"
        create_venv
    fi
else
    create_venv
fi

# Activate venv
echo -e "${YELLOW}Activating virtual environment...${NC}"
source "$VENV_DIR/bin/activate"
echo -e "${GREEN}✓ Virtual environment activated${NC}"

# Upgrade pip
echo -e "${YELLOW}Upgrading pip...${NC}"
pip install --upgrade pip > /dev/null
echo -e "${GREEN}✓ pip upgraded${NC}"

# Install base requirements
echo -e "${YELLOW}Installing base dependencies...${NC}"
pip install -r requirements.txt
echo -e "${GREEN}✓ Base dependencies installed${NC}"

# Check for GPU
echo ""
echo -e "${YELLOW}Checking for NVIDIA GPU...${NC}"
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    if [ -n "$GPU_NAME" ]; then
        echo -e "${GREEN}✓ Found GPU: $GPU_NAME${NC}"
        echo ""
        echo -e "${YELLOW}Install GPU support for FinBERT sentiment analysis? (Y/n)${NC}"
        echo "  This enables faster AI-powered sentiment analysis using your GPU."
        read -r response
        if [[ ! "$response" =~ ^[Nn]$ ]]; then
            echo -e "${YELLOW}Installing GPU dependencies (this may take a few minutes)...${NC}"
            pip install -r requirements-gpu.txt
            echo -e "${GREEN}✓ GPU dependencies installed${NC}"
        else
            echo -e "${BLUE}Skipping GPU dependencies (VADER sentiment will be used)${NC}"
        fi
    fi
else
    echo -e "${BLUE}No NVIDIA GPU detected. Using CPU-only mode.${NC}"
    echo "  VADER sentiment analysis will be used (fast and accurate for most use cases)."
fi

# Download NLTK data for VADER
echo ""
echo -e "${YELLOW}Downloading NLTK data for sentiment analysis...${NC}"
python3 -c "import nltk; nltk.download('vader_lexicon', quiet=True); nltk.download('punkt', quiet=True)"
echo -e "${GREEN}✓ NLTK data downloaded${NC}"

# Setup config
CONFIG_DIR="$SCRIPT_DIR/config"
if [ ! -f "$CONFIG_DIR/config.yaml" ]; then
    echo ""
    echo -e "${YELLOW}Creating configuration file...${NC}"
    cp "$CONFIG_DIR/config.example.yaml" "$CONFIG_DIR/config.yaml"
    echo -e "${GREEN}✓ Configuration file created at config/config.yaml${NC}"
    echo -e "${YELLOW}  Please edit config/config.yaml to add your API keys.${NC}"
fi

# Create launcher script
echo ""
echo -e "${YELLOW}Creating launcher scripts...${NC}"

cat > "$SCRIPT_DIR/stocker" << 'EOF'
#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/.venv/bin/activate"
python3 "$SCRIPT_DIR/src/main.py" "$@"
EOF
chmod +x "$SCRIPT_DIR/stocker"

cat > "$SCRIPT_DIR/stocker-gui" << 'EOF'
#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/.venv/bin/activate"
python3 "$SCRIPT_DIR/src/main.py" gui
EOF
chmod +x "$SCRIPT_DIR/stocker-gui"

echo -e "${GREEN}✓ Launcher scripts created${NC}"

# Final message
echo ""
echo -e "${GREEN}═══════════════════════════════════════════════════════════════════${NC}"
echo -e "${GREEN}                    Installation Complete!                          ${NC}"
echo -e "${GREEN}═══════════════════════════════════════════════════════════════════${NC}"
echo ""
echo -e "${BLUE}Next steps:${NC}"
echo ""
echo "  1. Edit config/config.yaml to add your API keys:"
echo "     - Finnhub (free): https://finnhub.io/"
echo "     - Alpha Vantage (optional): https://www.alphavantage.co/"
echo "     - NewsAPI (optional): https://newsapi.org/"
echo ""
echo "  2. Run Stocker:"
echo "     ${GREEN}./stocker scan${NC}              # Run a pre-market scan"
echo "     ${GREEN}./stocker analyze AAPL${NC}     # Analyze a specific stock"
echo "     ${GREEN}./stocker-gui${NC}              # Launch the GUI"
echo ""
echo "  3. Or use the Python module directly:"
echo "     ${GREEN}source .venv/bin/activate${NC}"
echo "     ${GREEN}python src/main.py --help${NC}"
echo ""
echo -e "${YELLOW}Happy trading! 📈${NC}"
echo ""
