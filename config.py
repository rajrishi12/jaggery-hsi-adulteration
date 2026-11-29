"""
Settings for the jaggery pipeline  -- edit this file to match your data.
"""

# folder number -> (jaggery type, sugar %, role)
#   role "train" : one block is used for training, any extra blocks for test
#   role "test"  : every block in the scan is a test block
# Folder names may contain extra text, e.g. "176(palm 10%)"; only the
# leading number is matched.
SCANS = {
    # palm
    "180": ("palm", 0, "train"),
    "176": ("palm", 10, "train"),
    "177": ("palm", 30, "train"),
    "178": ("palm", 50, "train"),
    "179": ("palm", 70, "train"),
    # sugarcane
    "129": ("sugarcane", 0, "train"),
    "132": ("sugarcane", 10, "train"),
    "161": ("sugarcane", 30, "train"),
    "160": ("sugarcane", 50, "train"),
    "162": ("sugarcane", 70, "train"),
    # pure sugar (same for both types)
    "181": ("sugar", 100, "train"),
    # separate TEST scans: sugar levels listed in PNG reading order
    # (left->right, top->bottom; see results/segmentation/)
    "151": ("sugarcane", [10, 30, 50, 70], "test"),
    "170": ("palm", [0, 10, 30, 50, 70, 100], "test"),
}

SUGAR_LEVELS = [0, 10, 30, 50, 70, 100]

# data / split
PIXELS_PER_BLOCK = 1000       # pixels sampled from each block for training
VAL_FRACTION = 0.2            # bottom part of each training block -> validation
TEST_PIXELS_PER_BLOCK = 2000  # pixels used to score each test block
MIN_BLOCK_PIXELS = 300        # smaller regions are ignored (noise, labels)

# preprocessing
TRIM_BANDS = (5, 5)           # drop noisy first / last bands
EDGE_EROSION = 3              # pixels removed from each block edge
GLARE_PERCENTILE = 99         # brightest pixels in a block are treated as glare
SG_WINDOW = 11                # Savitzky-Golay window (bands)
SG_ORDER = 2                  # Savitzky-Golay polynomial order

# feature extraction / models
PCA_BANDS = 30                # SVM/SVR work on PCA-compressed spectra
SVM_MAX_TRAIN = 4000          # SVM/SVR are slow: cap their training pixels
RANDOM_STATE = 42

# Specim IQ: the cube is the PNG rotated 90 deg anticlockwise.
# cube row = W-1-x, cube col = y   (set False for other cameras)
ANN_ROTATE_CCW = True

COLORS = {0: "#1b7837", 10: "#5aae61", 30: "#a6dba0",
          50: "#f1a340", 70: "#d6604d", 100: "#762a83"}
