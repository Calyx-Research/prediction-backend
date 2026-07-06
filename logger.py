import logging
import sys

def get_logger(name: str) -> logging.Logger:
    """
    Returns a logger configured to write to both the console and a central pipeline.log file.
    Only adds handlers if they haven't been added already to avoid duplicates.
    """
    logger = logging.getLogger(name)
    
    # If the logger already has handlers, assume it's already configured
    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File Handler
    try:
        file_handler = logging.FileHandler("pipeline.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        # Fallback if file cannot be created (e.g. permissions)
        print(f"Could not setup file logging: {e}")

    # Prevent logs from propagating to the root logger which might duplicate them
    logger.propagate = False

    return logger
