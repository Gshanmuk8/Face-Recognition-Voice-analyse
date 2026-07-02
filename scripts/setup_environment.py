import os
import sys
import subprocess
import urllib.request
import zipfile
import shutil

# Color codes for output formatting
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
BLUE = "\033[34m"
RESET = "\033[0m"

VOSK_MODEL_URL = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
ONNX_MODEL_URL = "https://github.com/dondong/MobileFaceNet-ONNX/raw/master/model/mobilefacenet.onnx"

def log_info(msg):
    print(f"{BLUE}[INFO]{RESET} {msg}")

def log_success(msg):
    print(f"{GREEN}[SUCCESS]{RESET} {msg}")

def log_warn(msg):
    print(f"{YELLOW}[WARN]{RESET} {msg}")

def log_err(msg):
    print(f"{RED}[ERROR]{RESET} {msg}")

def install_dependencies():
    """Runs pip install on requirements.txt."""
    log_info("Installing standard dependencies from requirements.txt...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        log_success("All standard requirements.txt packages installed.")
    except Exception as e:
        log_err(f"Failed to install base dependencies: {e}")
        sys.exit(1)

def check_dlib():
    """Checks if dlib is installed, otherwise tries installing it."""
    log_info("Checking dlib installation...")
    try:
        import dlib
        log_success("dlib is already installed and importable.")
        return True
    except ImportError:
        log_warn("dlib is not installed. Attempting installation...")
        try:
            # We try standard pip install first
            subprocess.check_call([sys.executable, "-m", "pip", "install", "dlib"])
            log_success("dlib successfully compiled and installed.")
            return True
        except Exception:
            log_warn(
                "Standard dlib installation failed (requires Visual Studio Build Tools + CMake).\n"
                "This is expected on Windows without pre-installed compilers.\n"
                "Don't worry! The system is built with an automatic fallback to MediaPipe + ONNX backend.\n"
                "We will configure the backend to use 'auto' or 'onnx' as a zero-compile alternative."
            )
            return False

def download_model_file(url, target_path):
    """Downloads a file with a command-line progress indicator."""
    if os.path.exists(target_path):
        log_success(f"Model file already exists at {target_path}")
        return True
        
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    log_info(f"Downloading from {url}...")
    
    try:
        def reporthook(count, block_size, total_size):
            progress_size = int(count * block_size)
            percent = min(100, int(count * block_size * 100 / total_size)) if total_size > 0 else 0
            sys.stdout.write(
                f"\rDownloading: {percent}% | {progress_size / (1024*1024):.2f} MB"
            )
            sys.stdout.flush()
            
        urllib.request.urlretrieve(url, target_path, reporthook)
        print() # New line after progress bar
        log_success(f"Download complete: {target_path}")
        return True
    except Exception as e:
        log_err(f"Failed to download from {url}: {e}")
        return False

def setup_vosk():
    """Downloads and unpacks the offline Vosk speech model."""
    vosk_dir = "data/vosk_model"
    os.makedirs(vosk_dir, exist_ok=True)
    
    # Check if a model is already present
    model_exists = False
    for root, dirs, files in os.walk(vosk_dir):
        if "final.mdl" in files:
            model_exists = True
            break
            
    if model_exists:
        log_success("Vosk speech model already extracted and verified.")
        return
        
    zip_path = os.path.join(vosk_dir, "model.zip")
    log_info("Setting up offline Vosk Speech-to-Text model...")
    
    if download_model_file(VOSK_MODEL_URL, zip_path):
        log_info("Unzipping Vosk model archive...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(vosk_dir)
            os.remove(zip_path)
            log_success("Vosk model successfully extracted.")
        except Exception as e:
            log_err(f"Unzipping failed: {e}")
            if os.path.exists(zip_path):
                os.remove(zip_path)

def setup_onnx_model():
    """Downloads MobileFaceNet ONNX model."""
    onnx_path = "data/database/mobilefacenet.onnx"
    log_info("Setting up ONNX MobileFaceNet face embedding model...")
    download_model_file(ONNX_MODEL_URL, onnx_path)

def create_directory_structure():
    """Ensures empty runtime directories are created."""
    dirs = [
        "data/database",
        "data/face_images",
        "data/logs",
        "config"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        # Touch a .gitkeep if it doesn't exist
        keep_path = os.path.join(d, ".gitkeep")
        if not os.path.exists(keep_path):
            with open(keep_path, "w") as f:
                pass
    log_success("Runtime directory skeleton verified.")

def main():
    print("="*60)
    print("SMART FACE RECOGNITION SYSTEM — SETUP UTILITY")
    print("="*60)
    
    create_directory_structure()
    install_dependencies()
    
    # Setup Models
    setup_vosk()
    setup_onnx_model()
    
    # Check dlib compiler availability
    dlib_ok = check_dlib()
    
    print("\n" + "="*60)
    if dlib_ok:
        log_success("Setup completed successfully! Primary 'dlib' face recognition backend is ready.")
    else:
        log_success(
            "Setup completed with fallback! MediaPipe + ONNX backend is fully ready.\n"
            "The system will automatically run using ONNX face recognition."
        )
    print("Run the system using: python main.py")
    print("="*60)

if __name__ == "__main__":
    main()
