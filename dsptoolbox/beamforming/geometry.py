"""
Points in space: grids and microphone arrays
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..helpers.gain_and_level import to_db
from ..helpers.other import _euclidean_distance_matrix
from ..plots import general_matrix_plot
from ..plots._style import _get_pyplot
from .enums import PointsProjection, SpatialDimension

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class BasePoints:
    """This is a base class for saving point data (like grids or mic
    arrays).

    """

    # ======== Constructor ====================================================
    def __init__(self, positions: dict) -> None:
        """Initiate a grid based on the positions dictionary that contains
        all vectors.

        Parameters
        ----------
        positions : dict
            Dictionary containing point positions. Use `'x'`, `'y'` and `'z'`
            as keys to pass array-like objects with the positions.

        Attributes
        ----------
        - `coordinates`: Coordinates of the grid points as numpy.ndarray with
          shape (point, coordinate xyz).
        - `number_of_points`: Number of points contained in the array.
        - `ndim`: Number of dimensions of grid.
        - `dimensions`: Dimensions in which the points are extended.
        - `extent`: dictionary with keys `'x'=(min_x, max_x)` and analogous for
          `'y'` and `'z'`.

        """
        for i in ("x", "y", "z"):
            assert i in positions, f"{i} values are missing"
        x = np.asarray(positions["x"]).squeeze()[None, ...]
        y = np.asarray(positions["y"]).squeeze()[None, ...]
        z = np.asarray(positions["z"]).squeeze()[None, ...]
        assert x.shape == y.shape and x.shape == z.shape, (
            "Shapes of x, y or z are not compatible"
        )
        new_r = np.append(x, y, axis=0)
        new_r = np.append(new_r, z, axis=0)
        self.coordinates = new_r.T

    # ======== Properties =====================================================
    @property
    def number_of_points(self) -> int:
        return self.coordinates.shape[0]

    @property
    def coordinates(self) -> NDArray[np.float64]:
        return self._coordinates.copy()

    @coordinates.setter
    def coordinates(self, new_r: NDArray[np.float64]) -> None:
        assert type(new_r) is np.ndarray, (
            "R vectors array should be of type numpy.ndarray"
        )
        # Check if grid is 1, 2 or 3D
        ndimensions = 3
        dimensions = ["x", "y", "z"]
        base_dimensions = ["x", "y", "z"]
        for i in range(new_r.shape[1]):
            if len(np.unique(new_r[:, i])) == 1:
                ndimensions -= 1
                dimensions.remove(base_dimensions[i])
        self.dim = dimensions
        self.ndim = ndimensions
        self._coordinates = new_r

    @property
    def extent(self) -> dict[str, list[float]]:
        extent = {}
        dims = ["x", "y", "z"]
        for i, d in enumerate(dims):
            min_val: float = float(np.min(self.coordinates[:, i]))
            max_val: float = float(np.max(self.coordinates[:, i]))
            extent[d] = [min_val, max_val]
        return extent

    # ======== distances ======================================================
    def get_distances_to_point(self, point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute distances (euclidean) from given point to all points of the
        object efficiently.

        Parameters
        ----------
        point : NDArray[np.float64]
            Point or points to which to compute the distances from all other
            points. Its shape should be (point, coordinate).

        Returns
        -------
        distances : NDArray[np.float64]
            Distances with shape (points, new_points).

        """
        point = np.asarray(point)
        if point.ndim == 1:
            point = point[None, ...]
        assert point.shape[1] == self.coordinates.shape[1], (
            f"Invalid shapes: {point.shape}, {self.coordinates.shape}"
        )
        return _euclidean_distance_matrix(self.coordinates, point).squeeze()

    # ======== Plotting =======================================================
    def plot_points(
        self, projection: PointsProjection = PointsProjection.Automatic
    ) -> tuple[Figure, Axes]:
        """Plot points in 2D or 3D plot depending on the actual points.

        Parameters
        ----------
        projection : PointsProjection, optional
            Projection for the plot. For points extending in three
            dimensions, the projection is always 3D. Default: Automatic.

        """
        threed = self.ndim == 3 or projection == PointsProjection.ThreeDimensional
        from mpl_toolkits.mplot3d import Axes3D

        fig, ax = _get_pyplot().subplots(
            1, 1, figsize=(7, 5), subplot_kw={"projection": "3d" if threed else None}
        )
        if threed:
            assert isinstance(ax, Axes3D)
            ax.scatter(
                xs=self.coordinates[:, 0],
                ys=self.coordinates[:, 1],
                zs=self.coordinates[:, 2],
            )
            ax.set_xlabel("$x$ / m")
            ax.set_ylabel("$y$ / m")
            ax.set_zlabel("$z$ / m")
        else:
            # Get right coordinates
            helper = dict(x=0, y=1, z=2)
            dim1 = helper[self.dim[0]]
            if self.ndim == 1:
                dim2 = dim1 - 1
            else:
                dim2 = helper[self.dim[1]]
            ax.scatter(
                x=self.coordinates[:, dim1],
                y=self.coordinates[:, dim2],
            )
            ax.set_xlabel(f"${self.dim[0]}$ / m")
            ax.set_ylabel(f"""${["x", "y", "z"][dim2]}$ / m""")
        fig.tight_layout()
        return fig, ax

    def find_nearest_point(
        self, point: NDArray[np.float64]
    ) -> tuple[int, NDArray[np.float64]]:
        """This method returns the coordinates and index of the nearest point
        to a given point using euclidean distance.

        Parameters
        ----------
        point : array-like
            Point coordinates (x, y, z) in an ordered array.

        Returns
        -------
        index : int
            Index of the nearest point.
        coord : NDArray[np.float64]
            Position vector with shape (x, y, z) of the nearest point.

        """
        point = np.asarray(point).squeeze()
        assert point.ndim == 1, "Passed vector is not broadcastable to a 1D-array"
        assert len(point) == 3, "Point must have exactly 3 dimensions (x, y, z)"
        dist = self.get_distances_to_point(point)
        index = int(np.argmin(dist))
        coord = self.coordinates[index, :]
        return index, coord


class Grid(BasePoints):
    """This class contains a grid to use for beamforming and all its metadata.
    This class is implemented only for right-hand systems with cartesian
    coordinates (in meters).

    """

    def __init__(self, positions: dict) -> None:
        """Construct a grid for beamforming by passing positions for the point
        coordinates in meters. Additionally, there is a class method
        (reconstruct_map_shape) that you can manually add to the object in
        order to obtain beamformer maps with an specific shape immediately
        instead of vector shape.

        Parameters
        ----------
        positions : dict, Pandas.DataFrame
            Dictionary or pandas dataframe containing point positions in
            meters. Use `'x'`, `'y'` and `'z'` as keys to pass array-like
            objects with the positions.

        """
        super().__init__(positions)

    def reconstruct_map_shape(self, map: NDArray[np.float64]) -> NDArray[np.float64]:
        """Placeholder for a user-defined map reconstruction. Here, it returns
        same given map. Use inheritance from the `Grid` class to overwrite this
        with an own implementation.

        Parameters
        ----------
        map : NDArray[np.float64]
            Map to be reshaped.

        Returns
        -------
        map : NDArray[np.float64]
            Reshaped map. Here with same passed shape as before.

        """
        return map


class Regular2DGrid(Grid):
    """This class creates a Grid object with a 2D, rectangular shape."""

    def __init__(
        self,
        line1: NDArray[np.float64],
        line2: NDArray[np.float64],
        dimensions: Sequence[SpatialDimension],
        value3: float,
    ) -> None:
        """Creates a rectangular 2d grid on a coincident plane with coordinate
        system. If you wish to create a non-coincident grid do it manually and
        pass positions to Grid.

        Parameters
        ----------
        line1 : array-like
            First line with values to define grid.
        line2 : array-like
            Second line that defines grid.
        dimensions : Sequence[SpatialDimension] with length 2
            Sequence of length 2 specifying in which coordinates the grid
            expands. For instance: `(SpatialDimension.X, SpatialDimension.Z)`
            means that `line1` corresponds to the x direction and `line2`
            corresponds to the z direction.
        value3 : float
            Value for the third coordinate.

        Attributes and Methods
        ----------------------
        - `coordinates`: Coordinates of the grid points as numpy.ndarray with
          shape (point, coordinate xyz).
        - `number_of_points`: Number of points contained in the array.
        - `ndim`: Number of dimensions of grid.
        - `dimensions`: Dimensions in which the points are extended.
        - `extent`: Dictionary with the extent of points in each coordinate.
          As an example for the x direction `'x': [min(x), max(x)]`.
        - `get_distances_to_point()`: Gets all point distances to a
          given point.
        - `find_nearest_point()`: Finds the index and coordinates of
          the nearest point to a given one.
        - `reconstruct_map_shape()`: Reshapes flattened map according to grid's
          shape.
        - `plot_map()`: Plots a given map (reconstructed or flattened).

        """
        assert len(dimensions) == 2, (
            "dimensions must contain exactly two entries specifying to "
            + "which directions line1 and line2 correspond"
        )
        assert len(set(dimensions)) == len(dimensions), "There are repeated dimensions"
        dimension_strs = [d.to_str() for d in dimensions]
        self.extent_dimensions = dimension_strs
        third_coordinate = np.asarray(value3).squeeze()
        assert third_coordinate.ndim == 0, "value3 can only be a single value"

        line1 = np.asarray(line1).squeeze()
        line2 = np.asarray(line2).squeeze()

        # For reconstructing the matrix later
        self.original_lengths = (len(line1), len(line2))
        dim1: NDArray[Any]
        dim2: NDArray[Any]
        dim1, dim2 = np.meshgrid(line1, line2, indexing="ij")

        flat1 = dim1.flatten()
        flat2 = dim2.flatten()
        coordinates = np.append(flat1[..., None], flat2[..., None], axis=1)
        coordinates = np.append(
            coordinates, np.ones((len(flat1), 1)) * third_coordinate, axis=1
        )

        # Convert to the positions dictionary
        base_dimensions = ["x", "y", "z"]
        base_dimensions.remove(dimension_strs[0])
        base_dimensions.remove(dimension_strs[1])
        super().__init__(
            {
                f"{dimension_strs[0]}": coordinates[:, 0],
                f"{dimension_strs[1]}": coordinates[:, 1],
                f"{base_dimensions[0]}": coordinates[:, 2],
            }
        )

    def reconstruct_map_shape(
        self, map_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Reshapes the map to be a matrix that fits the grid.

        Parameters
        ----------
        map_vector : NDArray[np.float64]
            Map (as a vector) to be reshaped.

        Returns
        -------
        map : NDArray[np.float64]
            Reshaped map.

        """
        assert map_vector.ndim == 1, "The passed map should be a vector (flattened)"
        assert len(map_vector) == self.number_of_points, (
            "Length of passed vector does not match the number of points"
        )
        return map_vector.reshape(self.original_lengths)

    def plot_map(
        self,
        map: NDArray[np.float64],
        range_db: float = 20,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot a map done with this type of grid.

        Parameters
        ----------
        map : NDArray[np.float64]
            Beamformer map.
        range_db : float, optional
            Range in dB to plot.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        # If map has not been reshaped by now...
        if len(map) == self.number_of_points:
            map = self.reconstruct_map_shape(map)
        assert map.shape == self.original_lengths, "Map shape does not match grid shape"
        # Get right extent
        ex = self.extent
        map = to_db(map, False, dynamic_range_db=500)
        fig, ax = general_matrix_plot(
            map,
            # First dimension vertical and second dimension horizontal
            range_x=ex[self.extent_dimensions[1]],
            range_y=ex[self.extent_dimensions[0]],
            range_z=range_db,
            xlabel=self.extent_dimensions[1] + " / m",
            ylabel=self.extent_dimensions[0] + " / m",
            zlabel="dBFS",
            colorbar=True,
            lower_origin=True,
            ax=ax,
        )
        return fig, ax


class Regular3DGrid(Grid):
    """Class for 3D regular Grids."""

    def __init__(
        self,
        line_x: NDArray[np.float64],
        line_y: NDArray[np.float64],
        line_z: NDArray[np.float64],
    ) -> None:
        """Constructor for a regular 3D grid.

        Parameters
        ----------
        line_x : array-like
            Line to define points along the x coordinate.
        line_y : array-like
            Line to define points along the y coordinate.
        line_z : array-like
            Line to define points along the z coordinate.

        Attributes and Methods
        ----------------------
        - `coordinates`: Coordinates of the grid points in meters as
          numpy.ndarray with shape (point, coordinate xyz).
        - `number_of_points`: Number of points contained in the array.
        - `ndim`: Number of dimensions of grid.
        - `dimensions`: Dimensions in which the points are extended.
        - `extent`: Dictionary with the extent of points in each coordinate.
          As an example for the x direction `'x': [min(x), max(x)]`.
        - `get_distances_to_point()`: Gets all point distances to a
          given point.
        - `find_nearest_point()`: Finds the index and coordinates of
          the nearest point to a given one.
        - `reconstruct_map_shape()`: Reshapes flattened map according to grid's
          shape.
        - `plot_map()`: Plots a given map (reconstructed or flattened).

        """
        line_x = np.asarray(line_x).squeeze()
        line_y = np.asarray(line_y).squeeze()
        line_z = np.asarray(line_z).squeeze()
        self.lines = (line_x, line_y, line_z)
        assert all([n.ndim == 1 for n in self.lines]), "Shape of lines is invalid"

        # For reconstructing the matrix later
        self.original_lengths = (len(line_x), len(line_y), len(line_z))
        xx: NDArray[Any]
        yy: NDArray[Any]
        zz: NDArray[Any]
        xx, yy, zz = np.meshgrid(line_x, line_y, line_z, indexing="ij")
        xx = xx.flatten()
        yy = yy.flatten()
        zz = zz.flatten()

        positions = np.append(xx[..., None], yy[..., None], axis=1)
        positions = np.append(positions, zz[..., None], axis=1)

        # Convert to the positions dictionary
        positions = {
            "x": positions[:, 0],
            "y": positions[:, 1],
            "z": positions[:, 2],
        }
        super().__init__(positions)

    def reconstruct_map_shape(
        self, map_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Reshapes the map to be a matrix that fits the grid.

        Parameters
        ----------
        map_vector : NDArray[np.float64]
            Map (as a vector) to be reshaped.

        Returns
        -------
        map : NDArray[np.float64]
            Reshaped map.

        """
        assert map_vector.ndim == 1, "The passed map should be a vector (flattened)"
        assert len(map_vector) == self.number_of_points, (
            "Length of passed vector does not match the number of points"
        )
        return map_vector.reshape(self.original_lengths)

    def plot_map(
        self,
        map: NDArray[np.float64],
        third_dimension: SpatialDimension,
        value_third_dimension: float,
        range_db: float = 20.0,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot a map done with this type of grid.

        Parameters
        ----------
        map : NDArray[np.float64]
            Beamformer map.
        third_dimension : SpatialDimension
            Dimension that is normal to the plotted plane.
        value_third_dimension : float
            Value for third dimension that should be plotted. The nearest
            possible value will be taken if it is not exact.
        range_db : float, optional
            Range in dB to plot.
        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        # If map has not been reshaped by now...
        if len(map) == self.number_of_points:
            map = self.reconstruct_map_shape(map)
        assert map.shape == self.original_lengths, "Map shape does not match grid shape"

        # Normal dimension to plane
        if third_dimension == SpatialDimension.X:
            ind_plane = np.argmin(np.abs(value_third_dimension - self.lines[0]))
            map = map[ind_plane, :, :]
            extent_dimensions = ["y", "z"]
        elif third_dimension == SpatialDimension.Y:
            ind_plane = np.argmin(np.abs(value_third_dimension - self.lines[1]))
            map = map[:, ind_plane, :]
            extent_dimensions = ["x", "z"]
        elif third_dimension == SpatialDimension.Z:
            ind_plane = np.argmin(np.abs(value_third_dimension - self.lines[2]))
            map = map[:, :, ind_plane]
            extent_dimensions = ["x", "y"]
        else:
            raise ValueError(f"{third_dimension} is not a valid dimension")

        # Get right extent
        ex = self.extent
        map = to_db(map, False, dynamic_range_db=500)
        fig, ax = general_matrix_plot(
            map,
            range_x=ex[extent_dimensions[1]],
            range_y=ex[extent_dimensions[0]],
            range_z=range_db,
            xlabel=extent_dimensions[1] + " / m",
            ylabel=extent_dimensions[0] + " / m",
            zlabel="dBFS",
            colorbar=True,
            lower_origin=True,
            ax=ax,
        )
        return fig, ax


class LineGrid(Grid):
    """Class for a line grid."""

    def __init__(
        self,
        line: NDArray[np.float64],
        dimension: SpatialDimension,
        value2: float,
        value3: float,
    ) -> None:
        """Constructor for a line grid. It is a line that goes in the
        direction of one of the coordinates. For a non-coincident line, create
        it manually using the Grid class.

        Parameters
        ----------
        line : array-like
            Position for the grid points (in meters) along the extended
            dimension.
        dimension : SpatialDimension
            Dimension along which line is extended.
        value2 : float
            Value for the second dimension. First dimension is the one along
            which the line is extended. Order goes x -> y -> z -> x -> etc.
        value3 : float
            Value for the third dimension.

        Attributes and Methods
        ----------------------
        - `coordinates`: Coordinates of the grid points in meters as
          numpy.ndarray with shape (point, coordinate xyz).
        - `number_of_points`: Number of points contained in the array.
        - `ndim`: Number of dimensions of grid.
        - `dimensions`: Dimensions in which the points are extended.
        - `extent`: Dictionary with the extent of points in each coordinate.
          As an example for the x direction `'x': [min(x), max(x)]`.
        - `get_distances_to_point()`: Method to get all point distances to a
          given point.
        - `find_nearest_point()`: Method to find the index and coordinates of
          the nearest point to a given one.

        """
        line = np.atleast_1d(np.squeeze(line))
        assert line.ndim == 1, "Line has an invalid shape"
        dimension_str = dimension.to_str()
        # Initialize with 4 values to later find second
        base_dimensions = ["x", "y", "z", "x"]
        # Get dimensions
        ind = base_dimensions.index(dimension_str)
        base_dimensions.pop(ind)
        dim2 = base_dimensions[ind]
        dim3 = list(set(["x", "y", "z"]) - set([dimension_str, dim2]))[0]

        self.extent_dimension = dimension_str
        # Initialize positions
        pos = {
            dimension_str: line,
            dim2: np.ones(len(line)) * value2,
            dim3: np.ones(len(line)) * value3,
        }
        super().__init__(pos)


class MicArray(BasePoints):
    """This class contains a microphone array with all its metadata."""

    # ======== Constructor ====================================================
    def __init__(self, positions: dict) -> None:
        """Initiate a MicArray based on the positions dictionary that contains
        all vectors.

        NOTE: It is assumed that the order of the positions coincides
        with the channel number of the signal that is later passed to the
        `Beamformer` class!

        Parameters
        ----------
        positions : dict
            Dictionary containing point positions. Use `'x'`, `'y'` and `'z'`
            as keys to pass array-like objects with the positions.

        Attributes and Methods
        ----------------------
        - `coordinates`: Coordinates of the grid points in meters as
          numpy.ndarray with shape (point, coordinate xyz).
        - `number_of_points`: Number of points contained in the array.
        - `ndim`: Number of dimensions of grid.
        - `dimensions`: Dimensions in which the points are extended.
        - `extent`: Dictionary with the extent of points in each coordinate.
          As an example for the x direction `'x': [min(x), max(x)]`.
        - `array_center_coordinates`: Coordinates of microphone at the center
          of array.
        - `array_center_channel_number`: Channel number corresponding to center
          microphone.
        - `aperture`: Total array's aperture based on largest microphones'
          distance to each other.
        - `min_distance`: Minimum microphone distance in array.
        - `get_distances_to_point()`: Method to get all point distances to a
          given point.
        - `find_nearest_point()`: Method to find the index and coordinates of
          the nearest point to a given one.
        - `hz_to_he()`: Converts frequency of Hz to dimensionless Helmholtz
          number (He) using array's aperture and the speed of sound.
        - `he_to_hz()`: Converts He to Hz.
        - `get_maximum_frequency_range()`: Returns the recommended frequency
          range (in Hz) to analyze using this array based on array's aperture
          and minimum distance between two microphones.

        """
        super().__init__(positions)
        # Initialize aperture and minimum distance between microphones as None
        # (computation is only done on demand)
        self.__array_center_coordinates: NDArray[np.float64] | None = None
        self.__array_center_channel_number: int | None = None
        self.__aperture: float | None = None
        self.__min_distance: float | None = None

    # ======== Properties =====================================================
    @property
    def aperture(self) -> float:
        if self.__aperture is None:
            self.__compute_aperture_min_distance()
        assert self.__aperture is not None
        return self.__aperture

    @property
    def min_distance(self) -> float:
        if self.__min_distance is None:
            self.__compute_aperture_min_distance()
        assert self.__min_distance is not None
        return self.__min_distance

    @property
    def array_center_coordinates(self) -> NDArray[np.float64]:
        if self.__array_center_coordinates is None:
            self.__compute_array_center()
        assert self.__array_center_coordinates is not None
        return self.__array_center_coordinates

    @property
    def array_center_channel_number(self) -> int:
        if self.__array_center_channel_number is None:
            self.__compute_array_center()
        assert self.__array_center_channel_number is not None
        return self.__array_center_channel_number

    def __compute_aperture_min_distance(self) -> None:
        """Method to trigger the computation for the array's aperture and
        minimum distance between microphones.

        """
        distances = self.get_distances_to_point(self.coordinates)
        np.fill_diagonal(distances, np.inf)
        self.__min_distance = np.min(distances)
        np.fill_diagonal(distances, -np.inf)
        self.__aperture = np.max(distances)

    def __compute_array_center(self) -> None:
        """Compute the coordinates and channel number of the microphone that
        lies closest to the array's center, and store them.

        """
        # Array center by averaging all mic positions
        center = np.mean(self.coordinates, axis=0)
        # Getting all distances
        distances = self.get_distances_to_point(center)
        # Get smallest distance
        ind = np.argmin(distances)
        self.__array_center_coordinates = self.coordinates[ind, :]
        self.__array_center_channel_number = int(ind)

    # ======== Helmholtz number and Frequency =================================
    def he_to_hz(self, he: float, c: float = 343) -> float:
        """This method returns the frequency in Hz that corresponds to a given
        Helmholtz number based on array's aperture.

        Parameters
        ----------
        he : float
            Helmholtz number.
        c : float
            Speed of sound in m/s. Default: 343.

        Returns
        -------
        f_hz : float
            Frequency in Hz that corresponds to the passed Helmholtz number.

        """
        return he * c / self.aperture

    def hz_to_he(self, f_hz: float, c: float = 343) -> float:
        """This method returns the Helmholtz number corresponds to a given
        frequency based on array's aperture.

        Parameters
        ----------
        f_hz : float
            Frequency in Hz.
        c : float
            Speed of sound in m/s. Default: 343.

        Returns
        -------
        he : float
            Helmholtz number corresponding to passed frequency.

        """
        return f_hz * self.aperture / c

    # ======== Maximum frequency range ========================================
    def get_maximum_frequency_range(self, lowest_he: float = 4, c: float = 343) -> list:
        """Computes maximum recommended frequency range in Hz for this
        microphone array based on lowest Helmholtz number and the criterion
        `min_distance = wavelength/2` (to avoid spatial aliasing).

        Parameters
        ----------
        lowest_he : float, optional
            Lowest Helmholtz number to be regarded as valid. Default: 4.
        c : float, optional
            Speed of sound in m/s. Default: 343.

        Returns
        -------
        f_range_hz : list
            Array with frequency range for this microphone array.

        """
        f_range_hz = [self.he_to_hz(lowest_he, c=c), c / self.min_distance / 2]
        return f_range_hz
