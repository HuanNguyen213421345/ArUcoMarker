import numpy as np
import cv2
import sys
import argparse
import time
from utils import ARUCO_DICT


def pose_estimation(frame, aruco_dict_type, camera_matrix, dist_coeffs,
                    marker_length=0.02, axis_length=0.01):
    """
    frame           : BGR frame from video stream
    camera_matrix   : Intrinsic matrix K (3x3)
    dist_coeffs     : Distortion coefficients (k1,k2,p1,p2,k3...) shape (N,) or (N,1)
    marker_length   : marker side length in meters (or any unit, but consistent)
    axis_length     : axis length to draw
    return          : frame with detected markers + axes
    """

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1) Get dictionary (new API)
    aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_type)

    # 2) Detector parameters (new API)
    try:
        params = cv2.aruco.DetectorParameters()
    except AttributeError:
        # very old versions
        params = cv2.aruco.DetectorParameters_create()

    # 3) Detect markers (prefer new ArucoDetector, fallback to old detectMarkers)
    corners, ids, rejected = None, None, None
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, rejected = detector.detectMarkers(gray)
    else:
        corners, ids, rejected = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

    # If markers are detected
    if ids is not None and len(corners) > 0:
        # Draw marker borders + ids
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        # Pose estimation
        if hasattr(cv2.aruco, "estimatePoseSingleMarkers"):
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, marker_length, camera_matrix, dist_coeffs
            )

            for rvec, tvec in zip(rvecs, tvecs):
                # rvec,tvec are shape (1,3) -> convert to (3,1) for drawFrameAxes
                rvec = rvec.reshape(3, 1)
                tvec = tvec.reshape(3, 1)
                cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, axis_length)
        else:
            # Fallback: manual solvePnP (rarely needed, but safe)
            objp = np.array([
                [-marker_length / 2,  marker_length / 2, 0],
                [ marker_length / 2,  marker_length / 2, 0],
                [ marker_length / 2, -marker_length / 2, 0],
                [-marker_length / 2, -marker_length / 2, 0]
            ], dtype=np.float32)

            for c in corners:
                imgp = c.reshape(-1, 2).astype(np.float32)
                ok, rvec, tvec = cv2.solvePnP(objp, imgp, camera_matrix, dist_coeffs)
                if ok:
                    cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, axis_length)

    return frame


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", "--K_Matrix", required=True, help="Path to calibration matrix (numpy .npy file)")
    ap.add_argument("-d", "--D_Coeff", required=True, help="Path to distortion coefficients (numpy .npy file)")
    ap.add_argument("-t", "--type", type=str, default="DICT_ARUCO_ORIGINAL",
                    help="Type of ArUCo tag to detect (must match utils.ARUCO_DICT keys)")
    ap.add_argument("-m", "--marker_length", type=float, default=0.02,
                    help="Marker side length in meters (or your chosen unit)")
    args = vars(ap.parse_args())

    if ARUCO_DICT.get(args["type"], None) is None:
        print(f"ArUCo tag type '{args['type']}' is not supported")
        sys.exit(0)

    aruco_dict_type = ARUCO_DICT[args["type"]]

    K = np.load(args["K_Matrix"])
    D = np.load(args["D_Coeff"])

    video = cv2.VideoCapture(0)
    time.sleep(2.0)

    while True:
        ret, frame = video.read()
        if not ret:
            break

        output = pose_estimation(frame, aruco_dict_type, K, D, marker_length=args["marker_length"])

        cv2.imshow("Estimated Pose", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    video.release()
    cv2.destroyAllWindows()
