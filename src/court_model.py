"""Badminton court geometry (meters) and calibration landmark definitions.

World frame: origin at one outer doubles court corner.
  X axis along the 13.40 m length (sideline direction), X in [0, 13.40]
  Y axis along the  6.10 m width  (endline direction),  Y in [0, 6.10]
  Z up.
Net runs across the court at X = 6.70 (center); net top at Z = NET_HEIGHT.
Short service lines are 1.98 m from the net on each side.
Singles sidelines set the service-court width to 5.18 m.
"""

COURT_LENGTH = 13.40   # X (doubles)
COURT_WIDTH = 6.10     # Y (doubles)
NET_HEIGHT = 1.55      # net top height at center
SHORT_SERVICE_DISTANCE = 1.98  # distance from net to short service line

# Singles court width and sideline offset from doubles sideline.
SINGLES_WIDTH = 5.18
SINGLES_SIDELINE_OFFSET = (COURT_WIDTH - SINGLES_WIDTH) / 2.0  # 0.46 m

# Singles long service line distance from back boundary.
SINGLES_LONG_SERVICE_OFFSET = 0.76

# Ordered list of landmarks the user clicks, by name -> 3D world coord (meters).
# The first 10 are on the ground (Z=0) and are used to fit the homography.
# The final four controls are two vertical post/net-top pairs.
GROUND_LANDMARKS = [
    ("outer corner  X0 Y0",     (0.00, 0.00, 0.0)),
    ("outer corner X13.4 Y0",   (13.40, 0.00, 0.0)),
    ("outer corner X13.4 Y6.1", (13.40, 6.10, 0.0)),
    ("outer corner  X0 Y6.1",   (0.00, 6.10, 0.0)),
    ("center line  X6.7 Y0",    (6.70, 0.00, 0.0)),
    ("center line  X6.7 Y6.1",  (6.70, 6.10, 0.0)),
    ("short svc L  X4.72 Y0",   (4.72, 0.00, 0.0)),
    ("short svc L  X4.72 Y6.1", (4.72, 6.10, 0.0)),
    ("short svc R  X8.68 Y0",   (8.68, 0.00, 0.0)),
    ("short svc R  X8.68 Y6.1", (8.68, 6.10, 0.0)),
]

# Vertical reference pairs: the net posts sit on the doubles sidelines.
# Post ground contacts overlap with center-line endpoints (landmarks 5-6),
# but the net-top points provide the non-coplanar constraints for a full
# 3x4 projection matrix.
_POST_FAR_Y = 0.0
_POST_NEAR_Y = COURT_WIDTH  # 6.10

POST_GROUND_LANDMARKS = [
    ("far net-post ground  (doubles sideline)",
     (6.70, _POST_FAR_Y, 0.0)),
    ("near net-post ground (doubles sideline)",
     (6.70, _POST_NEAR_Y, 0.0)),
]

NET_TOP_LANDMARKS = [
    ("far net-post top  (doubles sideline)",
     (6.70, _POST_FAR_Y, NET_HEIGHT)),
    ("near net-post top (doubles sideline)",
     (6.70, _POST_NEAR_Y, NET_HEIGHT)),
]

ALL_LANDMARKS = (
    GROUND_LANDMARKS + POST_GROUND_LANDMARKS + NET_TOP_LANDMARKS
)


def default_geometry():
    """Return the regulation court geometry used as calibration priors."""
    return {
        "length_m": COURT_LENGTH,
        "width_m": COURT_WIDTH,
        "center_x_m": COURT_LENGTH / 2.0,
        "short_service_left_x_m": COURT_LENGTH / 2.0 - SHORT_SERVICE_DISTANCE,
        "short_service_right_x_m": COURT_LENGTH / 2.0 + SHORT_SERVICE_DISTANCE,
        "net_height_m": NET_HEIGHT,
    }


def geometry_from_dict(geometry=None):
    """Merge a saved/fitted geometry dict with regulation defaults."""
    merged = default_geometry()
    if geometry:
        aliases = {
            "length": "length_m",
            "width": "width_m",
            "center_x": "center_x_m",
            "short_service_left_x": "short_service_left_x_m",
            "short_service_right_x": "short_service_right_x_m",
            "net_height": "net_height_m",
        }
        for key, value in dict(geometry).items():
            merged[aliases.get(key, key)] = float(value)
    return merged


def ground_landmarks(geometry=None):
    """Return ground landmarks for the supplied court geometry."""
    g = geometry_from_dict(geometry)
    length = g["length_m"]
    width = g["width_m"]
    center = g["center_x_m"]
    ssl = g["short_service_left_x_m"]
    ssr = g["short_service_right_x_m"]
    return [
        ("outer corner  X0 Y0",     (0.0, 0.0, 0.0)),
        ("outer corner XL Y0",      (length, 0.0, 0.0)),
        ("outer corner XL YW",      (length, width, 0.0)),
        ("outer corner  X0 YW",     (0.0, width, 0.0)),
        ("center line  XC Y0",      (center, 0.0, 0.0)),
        ("center line  XC YW",      (center, width, 0.0)),
        ("short svc L  XSL Y0",     (ssl, 0.0, 0.0)),
        ("short svc L  XSL YW",     (ssl, width, 0.0)),
        ("short svc R  XSR Y0",     (ssr, 0.0, 0.0)),
        ("short svc R  XSR YW",     (ssr, width, 0.0)),
    ]


def all_landmarks(geometry=None, post_ys=None):
    """Return all click landmarks for a geometry.

    ``post_ys`` is optional because actual post ground Y values are recovered
    from the clicked post bases during calibration.
    """
    g = geometry_from_dict(geometry)
    center = g["center_x_m"]
    width = g["width_m"]
    net_height = g["net_height_m"]
    if post_ys is None:
        post_ys = (0.0, float(width))
    far_y, near_y = map(float, post_ys)
    post_ground = [
        ("far net-post ground  (doubles sideline)", (center, far_y, 0.0)),
        ("near net-post ground (doubles sideline)", (center, near_y, 0.0)),
    ]
    net_top = [
        ("far net-post top  (doubles sideline)", (center, far_y, net_height)),
        ("near net-post top (doubles sideline)", (center, near_y, net_height)),
    ]
    return ground_landmarks(g) + post_ground + net_top


def court_wireframe_segments(post_ys=None, geometry=None):
    """Return list of (p0, p1) 3D segments for drawing the court + net overlay."""
    g = geometry_from_dict(geometry)
    length = g["length_m"]
    width = g["width_m"]
    center = g["center_x_m"]
    ssl = g["short_service_left_x_m"]
    ssr = g["short_service_right_x_m"]
    net_height = g["net_height_m"]
    if post_ys is None:
        post_ys = (0.0, float(width))
    far_y, near_y = map(float, post_ys)
    z = 0.0

    # Doubles boundary.
    boundary = [
        ((0, 0, z),         (length, 0, z)),
        ((length, 0, z),    (length, width, z)),
        ((length, width, z), (0, width, z)),
        ((0, width, z),     (0, 0, z)),
    ]
    # Singles sidelines.
    singles = [
        ((0, SINGLES_SIDELINE_OFFSET, z),
         (length, SINGLES_SIDELINE_OFFSET, z)),
        ((0, width - SINGLES_SIDELINE_OFFSET, z),
         (length, width - SINGLES_SIDELINE_OFFSET, z)),
    ]
    # Center line (net projection on ground).
    center_line = [((center, 0, z), (center, width, z))]
    # Short service lines.
    short_service = [
        ((ssl, 0, z), (ssl, width, z)),
        ((ssr, 0, z), (ssr, width, z)),
    ]
    # Singles long service lines (back service lines for singles).
    sls_left = SINGLES_LONG_SERVICE_OFFSET
    sls_right = length - SINGLES_LONG_SERVICE_OFFSET
    long_service = [
        ((sls_left, SINGLES_SIDELINE_OFFSET, z),
         (sls_left, width - SINGLES_SIDELINE_OFFSET, z)),
        ((sls_right, SINGLES_SIDELINE_OFFSET, z),
         (sls_right, width - SINGLES_SIDELINE_OFFSET, z)),
    ]
    # Net top segment (full doubles width).
    net = [
        ((center, 0, net_height), (center, width, net_height)),
    ]
    # Vertical posts at singles sideline positions.
    posts = [
        ((center, far_y, 0),  (center, far_y, net_height)),
        ((center, near_y, 0), (center, near_y, net_height)),
    ]

    return (
        boundary + singles + center_line + short_service
        + long_service + net + posts
    )
