"""
Utils Package untuk Rainfall Dashboard
Berisi helper functions dan utilities untuk preprocessing, validation, dan visualization
"""

from .helpers import (
    # Encoding functions
    encode_cyclical,
    
    # Categorization functions
    calculate_rainfall_category,
    calculate_flood_risk,
    
    # Data preparation
    prepare_input_features,
    create_lag_features,
    create_rolling_features,
    
    # Statistics & analysis
    calculate_statistics,
    filter_by_date_range,
    
    # Formatting functions
    format_date_range,
    format_metric_value,
    get_month_name,
    
    # Validation
    validate_input_range,
    
    # Export functions
    export_to_csv,
)

__version__ = "1.0.0"
__author__ = "Your Name"

__all__ = [
    # Encoding
    'encode_cyclical',
    
    # Categorization
    'calculate_rainfall_category',
    'calculate_flood_risk',
    
    # Data preparation
    'prepare_input_features',
    'create_lag_features',
    'create_rolling_features',
    
    # Statistics
    'calculate_statistics',
    'filter_by_date_range',
    
    # Formatting
    'format_date_range',
    'format_metric_value',
    'get_month_name',
    
    # Validation
    'validate_input_range',
    
    # Export
    'export_to_csv',
]

# Package metadata
PACKAGE_INFO = {
    'name': 'utils',
    'version': __version__,
    'description': 'Utility functions for Rainfall Prediction Dashboard',
    'author': __author__,
}

def get_package_info():
    """Return package information"""
    return PACKAGE_INFO

# Optional: Setup logging untuk utils package
import logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

# Formatter
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
console_handler.setFormatter(formatter)

# Add handler
if not logger.handlers:
    logger.addHandler(console_handler)