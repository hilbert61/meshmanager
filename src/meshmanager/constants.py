"""Module constants shared by the whole package.

The values are those of the ``position_flags`` namespace of
MeshManager 2.0.
"""

#: Marker for a missing item, e.g. the second region of a boundary face,
#: and default value of the external flags.
UNSET = -9999999

#: Position flag of an internal mesh item (used only on request, see
#: :meth:`meshmanager.mesh2d.Mesh2D.set_position_flags`).
flag_INTERNAL = 0  # noqa: N816

#: Position flag of a boundary mesh item.
flag_BOUNDARY = -1  # noqa: N816

__all__ = ["UNSET", "flag_BOUNDARY", "flag_INTERNAL"]
