import os
import logging
from logging.handlers import RotatingFileHandler

def setup_logging(config_manager) -> logging.Logger:
    """
    Sets up a centralized logger with dual handlers:
    1. A rotating file handler to log events persistently without infinite disk growth.
    2. A console stream handler to show logs in the CLI with colored readability prefixes.
    """
    log_config = config_manager.get("logging")
    level_str = log_config.get("level", "INFO").upper()
    log_dir = log_config.get("log_dir", "data/logs")
    log_file = log_config.get("log_file", "app.log")
    max_bytes = log_config.get("max_bytes", 10485760)
    backup_count = log_config.get("backup_count", 5)
    
    os.makedirs(log_dir, exist_ok=True)
    log_filepath = os.path.join(log_dir, log_file)
    
    # Resolve log level enum
    level = getattr(logging, level_str, logging.INFO)
    
    logger = logging.getLogger("FaceRecognitionSystem")
    logger.setLevel(level)
    
    # Avoid duplicate handlers if setup_logging is called multiple times
    if logger.handlers:
        return logger
        
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # File handler (Rotating)
    try:
        file_handler = RotatingFileHandler(
            log_filepath, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"[LoggingSetup] Warning: Could not initialize log file: {e}")
        
    # Console handler
    class ColorConsoleFormatter(logging.Formatter):
        """Adds simple console prefixes to differentiate log levels."""
        COLORS = {
            logging.DEBUG: "\033[36m[DEBUG]\033[0m",
            logging.INFO: "\033[32m[INFO]\033[0m",
            logging.WARNING: "\033[33m[WARN]\033[0m",
            logging.ERROR: "\033[31m[ERROR]\033[0m",
            logging.CRITICAL: "\033[41m\033[37m[CRIT]\033[0m"
        }
        
        def format(self, record):
            prefix = self.COLORS.get(record.levelno, "[INFO]")
            message = record.getMessage()
            # simple format: timestamp - LEVEL - message
            timestamp = self.formatTime(record, "%H:%M:%S")
            return f"[{timestamp}] {prefix} {message}"

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(ColorConsoleFormatter())
    console_handler.setLevel(level)
    logger.addHandler(console_handler)
    
    logger.info("Logging successfully initialized.")
    return logger
