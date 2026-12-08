# Constants for the record linkage project.
HARD_NEGATIVE_COUNT = 500
HARD_NEGATIVE_SIMILARITY = 0.78
MAX_BLOCK_SIZE = 200

# Keep the benchmark reproducible between runs.
RANDOM_SEED = 42
DUPLICATE_COUNT = 500

# Only these fields are used for record matching.
MATCH_COLUMNS = ["name", "address", "email", "phone", "username"]

ADDRESS_STOP_WORDS = {
    "street", "st", "road", "rd", "avenue", "ave", "lane", "ln",
    "drive", "dr", "court", "ct", "boulevard", "blvd", "unit", "apt",
}

NORMALISED_SUFFIX = "_norm"

DEFAULT_BLOCKING_COLUMNS = (
    "email_norm",
    "phone_norm",
    "username_norm",
)

DEFAULT_WEIGHTS = {
    "name_similarity": 0.25,
    "address_similarity": 0.25,
    "email_similarity": 0.20,
    "phone_similarity": 0.15,
    "username_similarity": 0.15,
}

DEFAULT_MATCH_THRESHOLD = 0.85
DEFAULT_REVIEW_THRESHOLD = 0.65
DEFAULT_MIN_COMPARABLE_FIELDS = 2

