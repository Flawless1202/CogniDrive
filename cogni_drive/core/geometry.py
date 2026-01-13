"""Provides foundational geometric shapes and computational geometry utilities.

This module, part of the `core` architectural layer, offers a suite of pure,
JAX-based tools for geometric operations. It is designed to be domain-agnostic,
providing the fundamental building blocks for representing objects and reasoning
about their spatial relationships.

Key functionalities include:
-   **Shape Definitions**: A set of `dataclass` structures for representing
    common geometric shapes like polygons, circles, and rectangles.
-   **Model Space vs. World Space**: A distinction is made between `ModelShape`
    (defined in a local, centered coordinate system) and general `Shape`
    (representing an object in the global "world" frame). This paradigm
    simplifies the process of representing dynamic entities, which are typically
    defined by a model shape and a kinematic state (position and orientation).
-   **Geometric Transformations**: Functions to convert between shape
    representations and to apply transformations like rotation and translation.
-   **Geometric Queries**: High-performance functions for essential checks such
    as collision detection (`do_shapes_overlap`) and line-of-sight analysis
    (`is_line_of_sight_clear`).

All functions are stateless and designed for JAX's functional, JIT-compilable
programming model.
"""

from __future__ import annotations

from enum import IntEnum

from jaxtyping import Float, ArrayLike
import jax
import jax.numpy as jnp
from flax.struct import dataclass

from cogni_drive.core.common import BooleanFlag, Scalar

__all__ = [
    "Shape",
    "Polygon",
    "Circle",
    "ModelShape",
    "ModelPolygon",
    "ModelRectangle",
    "ModelCircle",
    "compute_center",
    "convert_to_model_shape",
    "convert_to_model_polygon",
    "rotate_and_translate",
    "do_shapes_overlap",
    "is_line_of_sight_clear",
]

# Type alias for clarity in this module.
Point = Float[ArrayLike, "2"]
PointSequence = Float[ArrayLike, "N 2"]
Box = Float[ArrayLike, "4"]


class Orientation(IntEnum):
    """Specifies the geometric orientation of an ordered triplet of points."""

    COLLINEAR = 0
    CLOCKWISE = 1
    COUNTERCLOCKWISE = -1


@dataclass
class Shape:
    """Base class for all geometric shapes."""

    pass


@dataclass
class ModelShape(Shape):
    """A model shape that is centered at the origin and not rotated.

    This is a contract for shapes used to define dynamic entities, ensuring they
    are in a standardized "model space" before being transformed into the
    "world space" by kinematics.
    """

    pass


@dataclass
class Polygon(Shape):
    """Represents the N vertices `(x, y)` of a polygon in a general coordinate system.

    This class can represent arbitrary polygons, such as static obstacles in a
    map, or the result of transforming a `ModelShape` into the world frame.
    """

    vertices: PointSequence

    @property
    def bounding_box(self) -> Box:
        """Computes the axis-aligned bounding box of the polygon."""
        return _compute_bounding_box(self.vertices)

    @property
    def center(self) -> Point:
        """Computes the center of the polygon."""
        return jnp.mean(self.vertices, axis=0)


@dataclass
class ModelPolygon(ModelShape, Polygon):
    """A model polygon whose vertices are defined relative to the origin.

    This class uses multiple inheritance to be both a `ModelShape` (a contract
    that it's centered at the origin) and a `Polygon` (so it can be used with
    any function that operates on polygon vertices).

    Note:
        `flax.struct.dataclass` does not support `__post_init__`, so runtime
        validation of the centering constraint is not performed. It is the
        responsibility of the user to ensure that vertices passed to the
        constructor are already centered, for instance by using factory
        functions like `convert_to_model_shape`.
    """


@dataclass
class ModelRectangle(ModelShape):
    """Represents a rectangle centered at the origin, defined by its width and height."""

    width: Scalar
    height: Scalar


@dataclass
class Circle(Shape):
    """Represents a circle in a general coordinate system, defined by its center and radius."""

    center: Point
    radius: Scalar


@dataclass
class ModelCircle(ModelShape):
    """Represents a circle centered at the origin, defined by its radius."""

    radius: Scalar


def compute_center(shape: Shape) -> Point:
    """Calculates the center of a shape defined in a general coordinate system.

    Args:
        shape: The input shape (`Polygon` or `Circle`).

    Returns:
        The center point of the shape.

    Raises:
        ValueError: If the shape type is not supported.
    """
    if isinstance(shape, Polygon):
        return jnp.mean(shape.vertices, axis=0)
    if isinstance(shape, Circle):
        return shape.center

    raise ValueError(f"Unsupported shape type for center calculation: {type(shape)}")


def convert_to_model_shape(shape: Shape) -> ModelShape:
    """Converts a generic `Shape` into a `ModelShape` (centered at the origin).

    If the shape is already a `ModelShape`, it is returned unchanged. If it is a
    generic `Polygon` or `Circle`, it is centered and converted to its
    `ModelShape` equivalent.

    Args:
        shape: The input shape to convert.

    Returns:
        A `ModelShape` instance.

    Raises:
        ValueError: If the input shape type is not supported for conversion.
    """
    if isinstance(shape, ModelShape):
        return shape
    if isinstance(shape, Polygon):
        center = compute_center(shape)
        return ModelPolygon(vertices=shape.vertices - center)
    if isinstance(shape, Circle):
        return ModelCircle(radius=shape.radius)

    raise ValueError(f"Unsupported shape type for conversion: {type(shape)}")


def convert_to_model_polygon(
    shape: ModelShape, circle_num_vertices: int = 32
) -> ModelPolygon:
    """Converts a `ModelShape` into a `ModelPolygon`.

    This is useful for algorithms that need an explicit vertex representation,
    such as polygon-based collision detection.

    - `ModelPolygon` instances are returned as-is.
    - `ModelRectangle` instances are converted into 4-vertex polygons.
    - `ModelCircle` instances are approximated by a regular polygon.

    Args:
        shape: The input `ModelShape`.
        circle_num_vertices: The number of vertices to use when approximating a
            circle as a polygon.

    Returns:
        A `ModelPolygon` representation of the input shape.

    Raises:
        ValueError: If the input shape type is not supported for conversion.
    """
    if isinstance(shape, ModelPolygon):
        return shape
    if isinstance(shape, ModelRectangle):
        # w, h = shape.width / 2.0, shape.height / 2.0
        # vertices = jnp.array([[-w, -h], [w, -h], [w, h], [-w, h]])
        w, h = shape.width, shape.height / 2.0
        vertices = jnp.array([[-w + 1.0, -h], [1.0, -h], [1.0, h], [-w + 1.0, h]])
        return ModelPolygon(vertices=vertices)
    if isinstance(shape, ModelCircle):
        angles = jnp.linspace(0, 2 * jnp.pi, circle_num_vertices, endpoint=False)
        vertices = shape.radius * jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=1)
        return ModelPolygon(vertices=vertices)

    raise ValueError(f"Unsupported shape type for polygon conversion: {type(shape)}")


def rotate_and_translate(shape: ModelShape, angle: Scalar, translation: Point) -> Shape:
    """Rotates and translates a `ModelShape` to its position in the world frame.

    This function takes a shape defined in its local "model space" (centered at
    the origin) and applies rotation and translation to place it in the "world
    space".

    - For shapes with vertices (`ModelPolygon`, `ModelRectangle`), it returns a `Polygon`.
    - For a `ModelCircle`, it returns a `Circle` with an updated center.

    Args:
        shape: The input `ModelShape` to be transformed.
        angle: The angle of rotation in radians.
        translation: The translation vector (world position).

    Returns:
        A `Shape` instance (either a `Polygon` or a `Circle`) representing the
        shape in the world frame.

    Raises:
        ValueError: If the input shape type is not supported for transformation.
    """
    if isinstance(shape, (ModelPolygon, ModelRectangle)):
        # Convert to polygon first if it's a rectangle
        model_poly = convert_to_model_polygon(shape)
        rotated_vertices = _rotate_points(model_poly.vertices, angle)
        translated_vertices = rotated_vertices + translation
        return Polygon(vertices=translated_vertices)

    if isinstance(shape, ModelCircle):
        # Rotation does not change a circle's shape, only its position.
        return Circle(center=translation, radius=shape.radius)

    raise ValueError(
        f"Unsupported shape type for rotation and translation: {type(shape)}"
    )


def do_shapes_overlap(shape1: Shape, shape2: Shape) -> BooleanFlag:
    """Checks for overlap between two static shapes in the world frame.

    This function acts as a dispatcher to the correct static collision logic
    based on the shapes' types.

    Args:
        shape1: The first shape (e.g., `Circle`, `Polygon`) in the world frame.
        shape2: The second shape (e.g., `Circle`, `Polygon`) in the world frame.

    Returns:
        True if the shapes overlap, False otherwise.

    Raises:
        NotImplementedError: If a collision check for the given pair of shapes
            is not implemented.
    """
    # Case 1: Circle vs Circle
    if isinstance(shape1, Circle) and isinstance(shape2, Circle):
        dist_sq = jnp.sum((shape1.center - shape2.center) ** 2)
        radii_sum_sq = (shape1.radius + shape2.radius) ** 2
        return dist_sq < radii_sum_sq

    # Case 2 & 3 (Symmetric): Circle vs Polygon
    if isinstance(shape1, Circle) and isinstance(shape2, Polygon):
        return _do_circle_polygon_overlap(shape1, shape2)
    if isinstance(shape1, Polygon) and isinstance(shape2, Circle):
        return _do_circle_polygon_overlap(shape2, shape1)

    # Case 4: Polygon vs Polygon
    if isinstance(shape1, Polygon) and isinstance(shape2, Polygon):
        return _do_polygons_overlap(shape1, shape2)

    raise NotImplementedError(
        f"Overlap check between {type(shape1)} and {type(shape2)} not implemented."
    )


def is_line_of_sight_clear(
    observer_pos: Point,
    target_pos: Point,
    obstacle_polygon: Polygon,
) -> BooleanFlag:
    """Checks if the line of sight between an observer and a target is clear.

    This function determines if the straight line segment from `observer_pos` to
    `target_pos` is obstructed by a convex or concave polygon obstacle.

    Args:
        observer_pos: The (x, y) coordinates of the observer.
        target_pos: The (x, y) coordinates of the target.
        obstacle_polygon: An instance of the `Polygon` class representing the
            obstacle. The order of vertices matters for defining the edges.

    Returns:
        A boolean flag: True if the line of sight is clear (no intersection),
        False otherwise.
    """
    # Create the line segments (edges) of the polygon obstacle.
    edge_starts = obstacle_polygon.vertices
    edge_ends = jnp.roll(obstacle_polygon.vertices, shift=-1, axis=0)

    # Vectorize the intersection check over all edges of the obstacle.
    check_vs_obstacle_edges = jax.vmap(
        _do_segments_intersect, in_axes=(None, None, 0, 0)
    )

    intersections = check_vs_obstacle_edges(
        observer_pos, target_pos, edge_starts, edge_ends
    )

    # If any edge intersects, the line of sight is not clear.
    return ~jnp.any(intersections)


# ######################################################################################
# Private Helper Functions
# ######################################################################################


def _rotate_points(points: PointSequence, angle: Scalar) -> PointSequence:
    """Rotates a sequence of points around the origin by a given angle.

    Args:
        points: The input points to rotate.
        angle: The angle of rotation in radians.

    Returns:
        The rotated points.
    """
    cos_theta = jnp.cos(angle)
    sin_theta = jnp.sin(angle)
    rotation_matrix = jnp.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
    return jnp.einsum("ij,nj->ni", rotation_matrix, points)


def _compute_bounding_box(vertices: PointSequence) -> Box:
    """Computes the axis-aligned bounding box of a polygon's vertices.

    Args:
        vertices: A JAX array of shape (N, 2) representing the polygon's vertices.

    Returns:
        A JAX array of shape (4,) representing the bounding box as
        (xmin, ymin, xmax, ymax).
    """
    return jnp.concatenate([jnp.min(vertices, axis=0), jnp.max(vertices, axis=0)])


def _get_orientation(p: Point, q: Point, r: Point) -> Orientation:
    """Finds the orientation of the ordered triplet (p, q, r).

    This is determined by the sign of the cross-product of the vectors pq and qr.

    Args:
        p: The first point, shape (2,).
        q: The second point, shape (2,).
        r: The third point, shape (2,).

    Returns:
        The orientation, as a member of the `Orientation` enum.
    """
    # See https://www.geeksforgeeks.org/orientation-3-ordered-points/
    # for details of the formula.
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])

    # Use a small epsilon for floating-point comparisons.
    return jax.lax.cond(
        jnp.abs(val) < 1e-7,
        lambda: Orientation.COLLINEAR,
        lambda: jax.lax.select(
            val > 0, Orientation.CLOCKWISE, Orientation.COUNTERCLOCKWISE
        ),
    )


def _is_on_segment(p: Point, q: Point, r: Point) -> BooleanFlag:
    """Checks if point q lies on the line segment 'pr'.

    Note: This function assumes that the points p, q, and r are collinear.

    Args:
        p: The start point of the segment, shape (2,).
        q: The point to test, shape (2,).
        r: The end point of the segment, shape (2,).

    Returns:
        True if point q lies on segment 'pr', False otherwise.
    """
    return jnp.all((q >= jnp.minimum(p, r)) & (q <= jnp.maximum(p, r)))


def _do_segments_intersect(p1: Point, q1: Point, p2: Point, q2: Point) -> BooleanFlag:
    """Checks if line segment 'p1q1' and line segment 'p2q2' intersect.

    This function implements the standard geometric algorithm for line segment
    intersection, which handles both the general case of crossing segments and
    the special cases of collinear and overlapping segments.

    It includes a bounding box check as a fast rejection test.

    Args:
        p1: The start point of the first segment, shape (2,).
        q1: The end point of the first segment, shape (2,).
        p2: The start point of the second segment, shape (2,).
        q2: The end point of the second segment, shape (2,).

    Returns:
        True if the segments intersect, False otherwise.
    """
    # Broad phase: Check if the bounding boxes of the segments overlap.
    box1 = jnp.concatenate([jnp.minimum(p1, q1), jnp.maximum(p1, q1)])
    box2 = jnp.concatenate([jnp.minimum(p2, q2), jnp.maximum(p2, q2)])

    def _check_orientation_logic():
        # Narrow phase: The algorithm is based on checking the orientation of the
        # endpoints of each segment with respect to the other segment.
        # See: https://www.geeksforgeeks.org/check-if-two-given-line-segments-intersect/
        o1 = _get_orientation(p1, q1, p2)
        o2 = _get_orientation(p1, q1, q2)
        o3 = _get_orientation(p2, q2, p1)
        o4 = _get_orientation(p2, q2, q1)

        # General case: The segments cross each other.
        general_case = (o1 != o2) & (o3 != o4)

        # Special Cases: The segments are collinear and may overlap.
        sp1 = (o1 == Orientation.COLLINEAR) & _is_on_segment(p1, p2, q1)
        sp2 = (o2 == Orientation.COLLINEAR) & _is_on_segment(p1, q2, q1)
        sp3 = (o3 == Orientation.COLLINEAR) & _is_on_segment(p2, p1, q2)
        sp4 = (o4 == Orientation.COLLINEAR) & _is_on_segment(p2, q1, q2)

        return general_case | sp1 | sp2 | sp3 | sp4

    # Only perform the more expensive orientation checks if the bounding boxes overlap.
    return jax.lax.cond(
        _do_boxes_overlap(box1, box2),
        _check_orientation_logic,
        lambda: False,
    )


def _is_point_in_box(point: Point, box: Box) -> BooleanFlag:
    """Checks if a point is inside an axis-aligned bounding box.

    The check is inclusive of the boundary.

    Args:
        point: The (x, y) coordinates of the point to check.
        box: A JAX array of shape (4,) representing the bounding box as
            (xmin, ymin, xmax, ymax).

    Returns:
        True if the point is inside or on the boundary of the box, False otherwise.
    """
    xmin, ymin, xmax, ymax = box
    px, py = point
    return (px >= xmin) & (px <= xmax) & (py >= ymin) & (py <= ymax)


def _is_point_in_polygon(point: Point, polygon: Polygon) -> BooleanFlag:
    """Checks if a point is inside a polygon using the Ray Casting algorithm.

    This function implements a robust point-in-polygon test. It first performs
    an efficient check against the polygon's bounding box. If the point is
    inside the box, it then uses a ray casting algorithm to determine if the
    point is truly inside the polygon. This implementation correctly handles
    cases where the point lies exactly on the polygon's edges.

    Args:
        point: The (x, y) coordinates of the point to check.
        polygon: An instance of the `Polygon` class to check against.

    Returns:
        True if the point is inside or on the boundary of the polygon, False otherwise.
    """

    def _check_inside():
        """Performs the detailed ray-casting and on-edge checks."""
        edge_starts = polygon.vertices
        edge_ends = jnp.roll(polygon.vertices, shift=-1, axis=0)

        # 1. Check if the point lies exactly on any of the polygon's edges.
        is_collinear = (
            jax.vmap(_get_orientation, in_axes=(0, 0, None))(
                edge_starts, edge_ends, point
            )
            == Orientation.COLLINEAR
        )
        is_on_any_edge = jnp.any(
            jax.vmap(_is_on_segment, in_axes=(0, 0, None))(
                edge_starts, edge_ends, point
            )
            & is_collinear
        )

        # 2. Ray casting algorithm for points strictly inside.
        def ray_intersects_edge(edge_start, edge_end):
            """Checks if a horizontal ray from the point intersects an edge."""
            y_min, y_max = jnp.minimum(edge_start[1], edge_end[1]), jnp.maximum(
                edge_start[1], edge_end[1]
            )
            crosses_y = (point[1] > y_min) & (point[1] <= y_max)

            def true_fun():
                """Calculates intersection only if ray crosses in y-span."""
                delta_x = edge_end[0] - edge_start[0]
                delta_y = edge_end[1] - edge_start[1]
                # Avoid division by zero for horizontal lines.
                x_intersect = jax.lax.cond(
                    jnp.abs(delta_y) > 1e-7,
                    lambda: (point[1] - edge_start[1]) * delta_x / delta_y
                    + edge_start[0],
                    lambda: jnp.inf,  # Horizontal line above/below point.
                )
                return point[0] < x_intersect

            # Short-circuit the expensive intersection calculation if the ray
            # doesn't even cross the edge's y-range.
            return jax.lax.cond(crosses_y, true_fun, lambda: False)

        intersections = jax.vmap(ray_intersects_edge)(edge_starts, edge_ends)
        is_inside = (jnp.sum(intersections) % 2) == 1

        return is_inside | is_on_any_edge

    # Broad phase: efficiently discard points outside the polygon's bounding box.
    return jax.lax.cond(
        _is_point_in_box(point, polygon.bounding_box),
        _check_inside,
        lambda: False,
    )


def _distance_point_to_segment(p: Point, a: Point, b: Point) -> float:
    """Computes the minimum distance from a point to a line segment."""
    ab = b - a
    ap = p - a
    l2 = jnp.sum(ab**2)
    # Avoid division by zero for zero-length segments.
    l2 = jnp.where(jnp.abs(l2) < 1e-7, 1.0, l2)

    # Project p onto the line of the segment, clamping to the segment itself.
    t = jnp.clip(jnp.dot(ap, ab) / l2, 0.0, 1.0)
    projection = a + t * ab
    return jnp.linalg.norm(p - projection)


def _distance_point_to_polygon(point: Point, polygon: Polygon) -> float:
    """Computes the minimum distance from a point to a polygon.

    Returns 0 if the point is inside the polygon.
    """
    is_inside = _is_point_in_polygon(point, polygon)

    # Compute the minimum distance to all edges of the polygon.
    def get_min_dist_to_boundary() -> Scalar:
        edge_starts = polygon.vertices
        edge_ends = jnp.roll(polygon.vertices, shift=-1, axis=0)
        vmap_dist = jax.vmap(_distance_point_to_segment, in_axes=(None, 0, 0))
        distances = vmap_dist(point, edge_starts, edge_ends)
        min_dist_to_boundary = jnp.min(distances)

        return min_dist_to_boundary

    # If the point is inside, the distance is 0. Otherwise, it's the minimum
    # distance to its boundary.
    return jax.lax.cond(is_inside, lambda: 0.0, get_min_dist_to_boundary)


def _do_boxes_overlap(box1: Box, box2: Box) -> BooleanFlag:
    """Checks if two axis-aligned bounding boxes overlap."""
    # box format: (xmin, ymin, xmax, ymax)
    no_x_overlap = (box1[2] < box2[0]) | (box1[0] > box2[2])
    no_y_overlap = (box1[3] < box2[1]) | (box1[1] > box2[3])
    return ~(no_x_overlap | no_y_overlap)


def _do_circle_polygon_overlap(circle: Circle, polygon: Polygon) -> BooleanFlag:
    """Checks for static overlap between a circle and a polygon.

    An overlap occurs if the distance from the circle's center to the polygon
    is less than its radius.

    Args:
        circle: A `Circle` instance in the world frame.
        polygon: A `Polygon` instance in the world frame.

    Returns:
        True if they overlap, False otherwise.
    """
    # _distance_point_to_polygon returns 0 if the point is inside, correctly
    # handling that case.
    return _distance_point_to_polygon(circle.center, polygon) < circle.radius


def _do_polygons_overlap(poly1: Polygon, poly2: Polygon) -> BooleanFlag:
    """Performs static collision detection for two polygons.

    This function checks for overlap between two general polygons. It uses a
    broad-phase check on bounding boxes, followed by a narrow-phase check for
    edge intersections or containment.

    Args:
        poly1: The first polygon.
        poly2: The second polygon.

    Returns:
        A boolean flag: True if the polygons overlap, False otherwise.
    """

    def _check_detailed_collision():
        """Narrow phase: check edge intersections and containment."""
        # 1. Check for edge intersections.
        edge_starts1 = poly1.vertices
        edge_ends1 = jnp.roll(poly1.vertices, shift=-1, axis=0)
        edge_starts2 = poly2.vertices
        edge_ends2 = jnp.roll(poly2.vertices, shift=-1, axis=0)

        # Vmap over edges of poly2 for a single edge of poly1.
        check_one_vs_many = jax.vmap(_do_segments_intersect, in_axes=(None, None, 0, 0))
        # Vmap over edges of poly1.
        check_many_vs_many = jax.vmap(check_one_vs_many, in_axes=(0, 0, None, None))

        intersections = check_many_vs_many(
            edge_starts1, edge_ends1, edge_starts2, edge_ends2
        )
        any_intersection = jnp.any(intersections)

        # 2. Check for containment (one polygon completely inside another).
        # This case is not covered by edge intersections.
        # We only need to check one vertex from each polygon. If there are no
        # edge intersections, containment of one vertex implies containment
        # of the whole polygon.
        p1_in_p2 = _is_point_in_polygon(poly1.vertices[0], poly2)
        p2_in_p1 = _is_point_in_polygon(poly2.vertices[0], poly1)

        return any_intersection | p1_in_p2 | p2_in_p1

    # Broad phase: quickly discard non-colliding polygons using bounding boxes.
    boxes_overlap = _do_boxes_overlap(poly1.bounding_box, poly2.bounding_box)

    # Narrow phase: perform detailed check only if bounding boxes overlap.
    return jax.lax.cond(
        boxes_overlap,
        _check_detailed_collision,
        lambda: False,
    )
