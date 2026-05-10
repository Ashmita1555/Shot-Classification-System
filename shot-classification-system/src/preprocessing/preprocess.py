import cv2


def preprocess_frame(frame):

    # Resize
    frame = cv2.resize(
        frame,
        (1280, 720)
    )

    # LAB color space
    lab = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    # CLAHE enhancement
    clahe = cv2.createCLAHE(
        clipLimit=3.0,
        tileGridSize=(8, 8)
    )

    cl = clahe.apply(l)

    enhanced = cv2.merge((cl, a, b))

    frame = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )

    # Light denoising
    frame = cv2.GaussianBlur(
        frame,
        (3, 3),
        0
    )

    return frame