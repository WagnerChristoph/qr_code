"""Detect and sample QR symbols in images, including orientation and metadata."""

from dataclasses import dataclass, field
from math import atan2
from pathlib import Path

import numpy as np
from PIL import Image

from qr_code.util import ECLevel, FormatCoder, QRVersion, VersionCoder


# candidate area within an image for finder patterns as a collection of
# row-wise detections associated to the same area
@dataclass
class ActiveRowCluster:
    """Rows currently grouped as a candidate finder-pattern region."""

    # the spans in different rows of a finder pattern assigned to this cluster
    row_hits: list[tuple[int, int, int]] = field(default_factory=list)  # list of (y, start, end)
    sum_width: int = 0  # the sum of the widths of all detections
    last_y: int = 0  # index of the last row in which this cluster was detected
    min_x: int = 0  # the min x coordinate of this candidate area
    max_x: int = 0  # the max x coordinate of this candidate area

@dataclass
class FinderPattern:
    """Estimated center and bounds of a detected QR finder pattern."""

    mid_y: float = 0  # center y-coordinate
    mid_x: float = 0  # mean x-coordinate
    bbox_x: tuple[int, int] = (0, 0)
    bbox_y: tuple[int, int] = (0, 0)


class FinderPatternDetector:
    """Locate finder-pattern candidates using row-wise run-length ratios."""


    @classmethod
    def get_run_lengths(cls, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # find indices where pixel values change
        changes: np.ndarray = np.diff(arr)  # calculate differences
        change_idx: np.ndarray = np.where(changes!=0)[0] + 1  # calculate indices of value changes

        # add start/end boundaries
        run_starts: np.ndarray = np.concatenate(([0], change_idx))
        run_ends: np.ndarray = np.concatenate((change_idx, [arr.shape[0]]))

        run_lengths: np.ndarray = run_ends - run_starts
        run_vals: np.ndarray = arr[run_starts]
        return run_lengths, run_vals

    def _check_finderpattern_ratio(self, lengths: np.ndarray) -> bool:
        # check whether the given sequence of run lengths match the characteristic
        # ratio of run lengths of a horizontal/vertical scan of the finder pattern (1:1:3:1:1)

        total_length: int = np.sum(lengths)
        # calculate the average size of a single pixel,
        # as the sequence should be in total 7 pixels wide
        unit_size: float = total_length / 7.
        # from the expected pixel pattern calculate the expected widths
        expected: np.ndarray = np.array([1, 1, 3, 1, 1]) * unit_size
        # use as .5 pixels as tolerance (i.d. accepting .5-1.5 for a single pixel width)
        tolerance: float = unit_size * .5

        # check if all runs are within their accepted range
        if np.all(np.abs(lengths - expected) < tolerance):
            return True
        return False




    def find_finder_patterns(self, arr: np.ndarray) -> np.ndarray:
        """Find sequences in the given array (single row/column) of elements that match the characteristic 1:1:3:1:1: ratio
        sequence of the finder pattern.

        :param arr: An array representing a single row/column of the input image in which to detect the finder pattern.
        Must be a bool-typed 1D array.
        :return: A (N, 2)-shaped array containing the N sequences of (start, end)-coordinate tuples of detected finder pattern sequences
        contained in the input array.
        """
        if arr.ndim != 1:
            raise ValueError("invalid array shape")
        if not np.isdtype(arr.dtype, "bool"):
            raise ValueError("invalid dtype")
        
        run_lengths, run_vals = self.get_run_lengths(arr)
        expected_sequence: np.ndarray = np.array([False, True, False, True, False])

        detected_indices: list[tuple[int, int]] = []

        if run_lengths.shape[0] < 5:
            return np.array(detected_indices)  # sequence of runs too short

        for i in range(run_vals.shape[0] - 4):
            # check for the expected alternation pattern
            if np.array_equal(run_vals[i : i + 5], expected_sequence):
                # check if the run length ratio match
                sub_lengths: np.ndarray = run_lengths[i : i + 5]
                if self._check_finderpattern_ratio(sub_lengths):
                    # find start/end coordinates of detected finder pattern
                    start: int = np.sum(run_lengths[:i])
                    end: int = start + np.sum(sub_lengths)
                    detected_indices.append((start, end))
        return np.array(detected_indices)


    # convert a cluster (=candidate area for a finder pattern) into a finder pattern
    # or None, if candidate area was rejected
    def _finalize_cluster(self, cluster: ActiveRowCluster) -> FinderPattern | None:
        r: FinderPattern = FinderPattern()

        ys: np.ndarray = np.array([h[0] for h in cluster.row_hits])

        centers_x: np.ndarray = np.array([(h[1] + h[2]) / 2. for h in cluster.row_hits])
        min_y, max_y = int(np.min(ys)), int(np.max(ys))
        center_y: float = (min_y + max_y) / 2.
        # the observed height covers only the center square of the finder pattern (3/7 height),
        # calculate assumed height of full finder pattern to be able to compare to the full width (7 modules)
        height: int = int((max_y - min_y) * (7/3))
        avg_width: float = cluster.sum_width / float(len(cluster.row_hits))

        # reject not roughly square dimensions
        if height < avg_width *.5 or height > avg_width * 1.6:
            return None

        r.mid_y = center_y
        r.mid_x = np.mean(centers_x)
        r.bbox_x = (int(min([h[1] for h in cluster.row_hits])),
                    int(max([h[2] for h in cluster.row_hits])))
        r.bbox_y = (min_y, max_y)
        return r

    def find_cluster_x(self, arr: np.ndarray) -> list[FinderPattern]:
        """Detect in the given boolean 2D array (representing the scan data of an area potentially constituting a QR-code symbol) all finder patterns
        through row-wise analysis.

        :param arr: A 2D boolean array, constituting the image data in which to detect the finder patterns.
        :return: The list of detected finder patterns.
        """
        im_height, _ = arr.shape
        # the max number of subsequent (pixel) lines that a finder pattern in a candidate area may not be detected before that candidate area is considered finalized
        cluster_max_px_gap: int = 2
        # during iteration, the list of currently active candidate areas
        active_clusters: list[ActiveRowCluster] = []  # note: using list instead of set, as mutable dataclasses are unhashable
        finished_clusters: list[FinderPattern] = []  # the detected and finalized finder patterns

        for y in range(im_height):  # iterate row-wise
            row_spans: np.ndarray = self.find_finder_patterns(arr[y])  # find the current row's spans that match the distinctive finder pattern

            # purge any (as of this line) now finalized finder patterns from the active clusters
            still_active: list[ActiveRowCluster] = []
            for ac in active_clusters:
                # determine finalization through vertical distance of current to last detected row
                if y - ac.last_y > cluster_max_px_gap:
                    fin_cluster: FinderPattern | None = self._finalize_cluster(ac)
                    if fin_cluster is not None:
                        finished_clusters.append(fin_cluster)
                else:
                    still_active.append(ac)
            active_clusters = still_active

            # handle each detected span sequentially
            for start_x, end_x in row_spans:
                width: int = end_x - start_x
                matched: ActiveRowCluster | None = None

                # try to match span to an active cluster
                for cluster in active_clusters:
                    # check matching average width
                    avg_width: float = cluster.sum_width / len(cluster.row_hits)
                    matching_scale: bool = .5 * avg_width <= width <= 1.5 * avg_width
                    # check if center lies within cluster
                    within: bool = cluster.min_x <=((start_x + end_x) / 2) <= cluster.max_x

                    if matching_scale and within:
                        matched = cluster  # found matching cluster
                        break

                # update matched cluster
                if matched:
                    matched.row_hits.append((y, start_x, end_x))
                    matched.sum_width += width
                    matched.last_y = y
                    matched.min_x = min(matched.min_x, start_x)
                    matched.max_x = max(matched.max_x, end_x)

                # else, create new active cluster
                if matched is None:
                    c = ActiveRowCluster(sum_width=width,
                                        last_y=y,
                                        min_x=start_x,
                                        max_x=end_x)
                    c.row_hits.append((y, start_x, end_x))
                    active_clusters.append(c)

        # finally, finalized any still active cluster
        for ac in active_clusters:
            fin_cluster: FinderPattern | None = self._finalize_cluster(ac)
            if fin_cluster is not None:
                finished_clusters.append(fin_cluster)
        return list(finished_clusters)

@dataclass
class DecodedQRSymbol:
    """Sampled module matrix and format metadata extracted from a QR image."""

    # the decoded (sampled) QR-code symbol matrix
    data: np.ndarray 
    version: QRVersion
    ec_level: ECLevel
    pattern_idx: int  # the used data masking pattern

class ImageDecoder:
    """Find a QR symbol in an image and sample its modules into a matrix."""

    def __init__(self, p: Path) -> None:
        """Class for detecting, correcting/aligning and processing an input image containing a QR-code symbol into
        its pixel data matrix.

        :param p: The input image
        """
        with Image.open(p) as img:
            img.load()  # explicitly load image
            self._img: Image.Image = img

        # file is closed now, but core image object is not destroyed
        self._img = self._img.convert("1")  # to binary mode

        # load image as array
        self._arr: np.ndarray = np.array(self._img)
        self._arr = self._arr.astype(bool)


    def _detect_finder_patterns(self) -> tuple[FinderPattern, FinderPattern, FinderPattern]:
        """Locate the three finder patterns in the image data.

        :raises ValueError: If less or more finder patterns or a non-orthogonal system of finder patterns was detected.
        :return: The three located finder patterns in this object's image data as a tuple containing the finder patterns in the
        following order: bottom-left, top-left, top-right
        """

        detector: FinderPatternDetector = FinderPatternDetector()
        clusters: list[FinderPattern] = detector.find_cluster_x(self._arr)  # detect finder patterns through row-wise analysis
        if len(clusters) != 3:
            raise ValueError("invalid number of detected finder patterns")
        # todo: for additional resiliency, would need to confirm the potential finder patterns through column-wise analyis
        # of the columns intersecting the preliminary finder patterns

        # try to determine the arrangement of the 3 finder patterns, i.e. determine
        # the corner pattern, where the two vectors connecting to the other patterns are orthogonal
        for i in range(3):
            p1: FinderPattern = clusters[i]  # row pattern candidate
            p2, p3 = tuple((clusters[j] for j in range(3) if j != i))  # other points

            # connecting vectors
            v1: np.ndarray = np.array([p2.mid_x - p1.mid_x, p2.mid_y - p1.mid_y])  # vector p1 -> p2
            v2: np.ndarray = np.array([p3.mid_x - p1.mid_x, p3.mid_y - p1.mid_y]) # vector p1 -> p3

            # normalized dot product (=cos(α))
            cos_angle: float = abs(np.dot(v1, v2) / (np.linalg.norm(v2) * np.linalg.norm(v2)))
            # break on first (near) orthogonal constellation
            if cos_angle < .05:
                # now, determine which of the 2 vectors is the 'upper' one (the one from the
                # top left pattern to the top right one), i.e. the orientation of the orthogonal vectors
                # (which vector is clockwise 'after' the other) 
                # This is determined by using the sign of the (2x2) determinant, which signals either counter/clockwise rotation
                if v1[0] * v2[1] - v1[1] * v2[0] > 0:
                    return p3, p1, p2
                else:
                    return p2, p1, p3

        raise ValueError("could not determine orthogonal arrangement")

        
        #--------------------------------------- deprecated-------------------------------------------------
        # # determine which arrangement of finder patterns constitutes a orthogonal system
        # # by iterating over all possible permutations, calculate the cosine of the angle
        # # between the vectors created by two finder patterns to the third using the dot product, and
        # # stopping as soon as a large enough (<85°) angle is found

        # for c1, c2, c3 in itertools.permutations(clusters):
        #     v1: np.ndarray = np.array([c1.mid_x - c2.mid_x, c1.mid_y - c2.mid_y])  # vector c2 -> c1
        #     v2: np.ndarray = np.array([c3.mid_x - c2.mid_x, c3.mid_y - c2.mid_y])  # vector c2 -> c3
        #     if (np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))) <= .05:  # cos(α) = a*b / |a| |b|
        #         return c1, c2, c3
        # raise ValueError("could not determine orthogonal arrangement")


    def _rotation_alignment(self) -> tuple[FinderPattern, FinderPattern, FinderPattern]:
        """Detect the finder patterns, and subsequently rotate this object's image such that the detected QR-code symbol
        is aligned with the horizontal/vertical axes, if needed. Return the resulting (updated) finder pattern locations
        after the rotation.

        :return: The 3 detected finder patterns of the potential QR-code symbol in this object's image data,
        aligned with the coordinate axes, in the following order: bottom-left, top-left, top-right
        """


        p_bl: FinderPattern  # bottom left pattern
        p_tl: FinderPattern  # top left (=corner) pattern
        p_tr: FinderPattern  # top right pattern

        p_bl, p_tl, p_tr = self._detect_finder_patterns()
        # calculate the angle between the 'upper' vector (top-left pattern to top-right) 
        # and the horizontal x-axis by leveraging the created right-angled triangle, with
        # the adjacent side being Δx, the opposide side Δy (of said vector)
        # and therefore enabling use of the tangent
        phi: float = np.rad2deg(atan2(p_tr.mid_y - p_tl.mid_y, p_tr.mid_x - p_tl.mid_x))
        if abs(phi) > .5:
            # rotate image by calculated angle
            self._img = self._img.rotate(phi, expand=True, resample=Image.Resampling.NEAREST, fillcolor=1)

            # and update array
            self._arr: np.ndarray = np.array(self._img)
            self._arr = self._arr.astype(bool)

            # update finder pattern
            p_bl, p_tl, p_tr = self._detect_finder_patterns()

            # check rotated image
            phi = np.rad2deg(atan2(p_tr.mid_y - p_tl.mid_y, p_tr.mid_x - p_tl.mid_x))
            if abs(phi) > .5:
                raise ValueError("could not align image through rotation")
        return p_bl, p_tl, p_tr

    def _decode_version_info_1(self, finder_pattern_tr: FinderPattern, unit_px_size: int) -> QRVersion:
        """Based on the detected upper-right finder pattern and a calculated module size, read and decode
        the 'Version Information 1' field.

        :param finder_pattern_tr: The upper-right finder pattern as detected in this object's image.
        :param unit_px_size: The detected (preliminary) module size (number of pixels per module).
        :return: The encoded version.
        """
        
        # based of the upper-right finder pattern, calculate the upper-left sampling starting point
        # for the 6x3 version information
        ver_x_start = int(finder_pattern_tr.mid_x - unit_px_size * 7)
        ver_y_start = int(finder_pattern_tr.mid_y - unit_px_size * 3)
        ver_gy, ver_gx = np.meshgrid(ver_y_start + np.arange(6) * unit_px_size, ver_x_start + np.arange(3) * unit_px_size)

        # sample a the grid points, and convert to 1D-bitstream by flattening (row-wise) and reverse (MSB-first)
        version_bits = (self._arr[ver_gy, ver_gx].T.flatten())[::-1]
        version_bits ^= True  # invert (since dark pixel are binary ones ('True'), but in the image input represented as 'False')
        # convert to binary (via a string) and decode the version
        version_raw: int = VersionCoder().decode(int("".join(version_bits.astype(int).astype(str)), 2))
        if not (1 <= version_raw <= 40):
            raise ValueError("invalid version information 1")
        return QRVersion(version_raw)

    def _decode_format_info(self, m: np.ndarray) -> tuple[ECLevel, int]:
        """From the raw sampling array of the QR-code symbol, decode the 'Format Information' field.

        :param m: The raw sampling array representing the QR-code symbol, consisting of a 2D boolean array, where True = light module.
        :return: The decoded Format Information, consisting of the used error correction level and data masking pattern index.
        """
        # decode format information
        fi: np.ndarray = np.concat((m[0:9, 8], m[8, 0:8][::-1]))  # extract the bits of the row and column of the upper-left format information
        fi_mask: np.ndarray = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1], dtype=bool)  # mask out timing pattern
        fi = (fi[fi_mask])[::-1]  # reverse (MSB-first)
        fi ^= True  # invert (dark pixel=1)

        return FormatCoder().decode(int("".join(fi.astype(int).astype(str)), 2))  # convert to integer (via string) and decode

    def _sample_timing_pattern(self, unit_px_size: int, origin_x: int, origin_y: int, finder_pattern_tr: FinderPattern, finder_pattern_bl: FinderPattern) -> tuple[int, int]:
        """Sample the timing pattern in this object's image data to calculate the average module size (in pixels) in x and y direction.

        :param unit_px_size: The preliminary calculated unit size (number of pixels per module)
        :param origin_x: The QR-code symbol's pixel x-coordinate of the upper-left corner in this object's image data
        :param origin_y: The QR-code symbol's pixel y-coordinate of the upper-left corner in this object's image data
        :param finder_pattern_tr: The detected top-right finder pattern
        :param finder_pattern_bl: The detected bottom-left finder pattern
        :return: The calculated unit sizes in (x, y)-directions.
        """
        timing_pattern_sampling_point: int = int((6.5 * unit_px_size))
        timing_start: int = 7 * unit_px_size  # timing pattern starting offset

        # sample timing pattern column/row (between limiting finder patterns)
        timing_row: np.ndarray = self._arr[origin_y + timing_pattern_sampling_point,
                                           origin_x + timing_start : int(finder_pattern_tr.mid_x - 3.5 * unit_px_size)]
        timing_col: np.ndarray = self._arr[origin_y + timing_start : int(finder_pattern_bl.mid_y - 3.5 * unit_px_size), 
                                           origin_x + timing_pattern_sampling_point]

        # calculate the pixel size as average spacing of the timing pattern
        unit_size_x: int = int(np.mean(FinderPatternDetector.get_run_lengths(timing_row)[0][1:-1]))  # skip first and last run (may be leftover from finder pattern)
        unit_size_y: int = int(np.mean(FinderPatternDetector.get_run_lengths(timing_col)[0][1:-1]))
        return unit_size_x, unit_size_y

    def decode_image(self) -> DecodedQRSymbol:
        """Decode this object's image of a QR-code symbol into a numpy array representing the QR-code symbol's modules. At first, tries
        to detect the 3 finder patterns, calculates a module size based on their location, read the version/format information fields
        and samples the symbol into a 2D boolean array.

        :return: The detected QR code symbol with associated fields.
        """

        p_bl: FinderPattern  # bottom left pattern
        p_tl: FinderPattern  # top left (=corner) pattern
        p_tr: FinderPattern  # top right pattern

        try:
            p_bl, p_tl, p_tr = self._rotation_alignment()
        except ValueError as e:
            raise ValueError("error detecting finder patterns") from e

        unit_size: int = int(np.round(((p_tl.bbox_x[1] - p_tl.bbox_x[0]) + (p_tr.bbox_x[1] - p_tr.bbox_x[0])) / 14))  # calculate the module size from the dimensions of the finder patterns with known side length (7 modules each)
        version_raw: int = int(np.round((((p_tr.mid_x - p_tl.mid_x) / unit_size) - 10) / 4))
        if not (1 <= version_raw <= 40):
            raise ValueError("invalid detected preliminary version")
        prem_version: QRVersion = QRVersion(version_raw)  # preliminary version based on calculated module size

        # the pixel coordinates within the image of the upper left corner of the qr code itself (based on the top left pattern's center)
        qr_origin_x: int = int(p_tl.mid_x - 3.5 * unit_size)
        qr_origin_y: int = int(p_tl.mid_y - 3.5 * unit_size)

        try:
            if prem_version >= 7:
                prem_version = self._decode_version_info_1(p_tr, unit_size)  # determine actually encoded version
                # todo: for any error, try to decode the version 2 field

            unit_size_x, unit_size_y = self._sample_timing_pattern(unit_size, qr_origin_x, qr_origin_y, p_tr, p_bl)

            num_mod: int = prem_version.modules  # number of pixels in every direction
        except ValueError as e:
            raise ValueError("error detecting QR-code symbol") from e

        # create sampling grid (sampling at the pixels' center)
        sample_rows: np.ndarray = (qr_origin_y + (.5 * unit_size_y) + np.arange(num_mod) * unit_size_y).astype(int)
        sample_cols: np.ndarray = (qr_origin_x + (.5 * unit_size_x) + np.arange(num_mod) * unit_size_x).astype(int)
        # todo: sample 3x3 grid (and average) for each pixel

        # todo: for larger versions: use the alignment pattern grid for additional accuracy/resiliency


        yv, xv = np.meshgrid(sample_rows, sample_cols)
        d = self._arr[yv, xv].T  # sample the image at grid coordinates

        # decode format information
        fi: np.ndarray = np.concat((d[0:9, 8], d[8, 0:8][::-1]))  # extract the bits of the row and column of the upper-left format information
        fi_mask: np.ndarray = np.array([1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1], dtype=bool)  # mask out timing pattern
        fi = (fi[fi_mask])[::-1]  # reverse (MSB-first)
        fi ^= True  # invert (dark pixel=1)

        # decode format information
        ec_level: ECLevel
        pattern: int
        ec_level, pattern = self._decode_format_info(d)
        return DecodedQRSymbol(~d, prem_version, ec_level, pattern)  # invert data matrix, so that boolean 'True' represents dark modules
