import argparse
import sys
import os
import signal
import logging

# Ensure project root is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.infrastructure.config_manager import ConfigManager
from src.infrastructure.logging_setup import setup_logging
from src.application.orchestrator import MainOrchestrator

def parse_args():
    """Parses CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Smart Face Recognition System with Intelligent Voice Interface"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.yaml", 
        help="Path to YAML configuration file"
    )
    parser.add_argument(
        "--backend", 
        choices=["auto", "dlib", "onnx"], 
        default=None, 
        help="Override face engine backend (default: auto)"
    )
    parser.add_argument(
        "--device", 
        type=int, 
        default=None, 
        help="Override camera device index"
    )
    parser.add_argument(
        "--no-voice", 
        action="store_true", 
        help="Disable offline speech-to-text voice enrollment dialog"
    )
    return parser.parse_args()

def main():
    # 1. Parse arguments
    args = parse_args()
    
    # 2. Load configuration
    config_manager = ConfigManager(args.config)
    
    # Apply CLI argument overrides to config
    if args.backend:
        config_manager.raw_config["backend"] = args.backend
    if args.device is not None:
        config_manager.raw_config["camera"]["device_index"] = args.device
    if args.no_voice:
        config_manager.raw_config["voice"]["stt_enabled"] = False
        
    # 3. Setup structured logger
    logger = setup_logging(config_manager)
    logger.info("="*50)
    logger.info("Initializing Face Recognition + Voice Interface System")
    logger.info("="*50)
    
    # Log environment info
    logger.info(f"Python Runtime: {sys.version.split()[0]}")
    logger.info(f"Operating System: {sys.platform}")
    
    orchestrator = None
    try:
        # 4. Instantiate and execute the system orchestrator
        orchestrator = MainOrchestrator(config_manager)
        
        # Intercept interrupt signals to stop loop gracefully
        def signal_handler(sig, frame):
            logger.info("Termination signal received. Exiting loop...")
            if orchestrator:
                orchestrator.shutdown()
            sys.exit(0)
            
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        # Start main processing loop
        orchestrator.start()
        
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received. Shutting down system...")
    except Exception as e:
        logger.critical(f"Unhandled system exception: {e}", exc_info=True)
        return 1
    finally:
        if orchestrator:
            orchestrator.shutdown()
        logger.info("Application execution terminated.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
