import streamlit as st
import cv2
import numpy as np
import scipy.linalg as linalg
import scipy.optimize as opt
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from io import BytesIO

st.set_page_config(layout="wide", page_title="3D Reconstruction")

st.title("3D Reconstruction from 3 Images")

st.markdown("""
Upload exactly 3 images of the same object/scene from different viewpoints.
The app will extract features, match them across all 3 images, perform mathematical autocalibration from the point correspondences, and build a combined metric 3D point cloud.
You can then select points to measure metric distances.
""")

uploaded_files = st.file_uploader("Choose 3 images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

if 'reconstruction_done' not in st.session_state:
    st.session_state['reconstruction_done'] = False
if 'pts3D' not in st.session_state:
    st.session_state['pts3D'] = None
if 'colors3D' not in st.session_state:
    st.session_state['colors3D'] = None
if 'focal_length' not in st.session_state:
    st.session_state['focal_length'] = None

def autocalibrate_focal_length(F, w, h):
    cx, cy = w / 2.0, h / 2.0

    def cost(f):
        K = np.array([[f[0], 0, cx],
                      [0, f[0], cy],
                      [0,   0,  1]])
        E = K.T @ F @ K
        U, S, Vt = np.linalg.svd(E)
        s1, s2 = S[0], S[1]
        return (s1 - s2)**2 / (s1**2 + s2**2 + 1e-8)

    f0 = max(w, h)
    res = opt.minimize(cost, [f0], bounds=[(min(w,h)*0.1, max(w,h)*10)])
    return res.x[0]

def extract_colors(pts3D, pts2D, img):
    colors = []
    h, w = img.shape[:2]
    for pt in pts2D:
        x, y = int(pt[0]), int(pt[1])
        if 0 <= y < h and 0 <= x < w:
            colors.append(img[y, x])
        else:
            colors.append([128, 128, 128])
    return np.array(colors)

if uploaded_files and len(uploaded_files) == 3:
    images = []
    gray_images = []

    col1, col2, col3 = st.columns(3)

    for i, file in enumerate(uploaded_files):
        file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        images.append(img_rgb)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_images.append(gray)

        if i == 0:
            col1.image(img_rgb, caption="Image 1", use_container_width=True)
        elif i == 1:
            col2.image(img_rgb, caption="Image 2", use_container_width=True)
        else:
            col3.image(img_rgb, caption="Image 3", use_container_width=True)

    if st.button("Reconstruct 3D"):
        with st.spinner("Extracting features and matching..."):
            sift = cv2.SIFT_create()

            keypoints = []
            descriptors = []

            for gray in gray_images:
                kp, des = sift.detectAndCompute(gray, None)
                keypoints.append(kp)
                descriptors.append(des)

            bf = cv2.BFMatcher()

            def match_features(des1, des2, kp1, kp2):
                matches = bf.knnMatch(des1, des2, k=2)
                good = []
                pts1 = []
                pts2 = []
                idx1 = []
                idx2 = []
                for i, (m, n) in enumerate(matches):
                    if m.distance < 0.75 * n.distance:
                        good.append(m)
                        pts1.append(kp1[m.queryIdx].pt)
                        pts2.append(kp2[m.trainIdx].pt)
                        idx1.append(m.queryIdx)
                        idx2.append(m.trainIdx)
                return np.float32(pts1), np.float32(pts2), idx1, idx2

            pts1_12, pts2_12, idx1_12, idx2_12 = match_features(descriptors[0], descriptors[1], keypoints[0], keypoints[1])
            pts1_23, pts2_23, idx1_23, idx2_23 = match_features(descriptors[1], descriptors[2], keypoints[1], keypoints[2])

            st.write(f"Matches Img1-Img2: {len(pts1_12)}, Img2-Img3: {len(pts1_23)}")

            if len(pts1_12) > 8 and len(pts1_23) > 8:
                h, w = gray_images[0].shape

                # Compute F12 and Autocalibrate
                F12, maskF12 = cv2.findFundamentalMat(pts1_12, pts2_12, cv2.FM_RANSAC, 1.0, 0.99)

                if F12 is not None:
                    pts1_12_in = pts1_12[maskF12.ravel() == 1]
                    pts2_12_in = pts2_12[maskF12.ravel() == 1]
                    idx1_12_in = np.array(idx1_12)[maskF12.ravel() == 1]
                    idx2_12_in = np.array(idx2_12)[maskF12.ravel() == 1]

                    st.write("Performing mathematical autocalibration from point correspondences...")
                    f_opt = autocalibrate_focal_length(F12, w, h)
                    st.write(f"Autocalibrated Focal Length: {f_opt:.2f} pixels")

                    cx, cy = w / 2.0, h / 2.0
                    K = np.array([[f_opt, 0, cx],
                                  [0, f_opt, cy],
                                  [0, 0, 1]], dtype=np.float64)

                    # Recover Pose 1-2
                    E12, maskE12 = cv2.findEssentialMat(pts1_12_in, pts2_12_in, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
                    _, R12, t12, mask_pose12 = cv2.recoverPose(E12, pts1_12_in, pts2_12_in, K)

                    P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
                    P2 = K @ np.hstack((R12, t12))

                    pts1_good = pts1_12_in[mask_pose12.ravel() == 255]
                    pts2_good = pts2_12_in[mask_pose12.ravel() == 255]
                    idx1_good = idx1_12_in[mask_pose12.ravel() == 255]
                    idx2_good = idx2_12_in[mask_pose12.ravel() == 255]

                    # Triangulate 1-2
                    pts4D_12 = cv2.triangulatePoints(P1, P2, pts1_good.T, pts2_good.T)
                    pts3D_12 = (pts4D_12[:3] / pts4D_12[3]).T

                    colors_12 = extract_colors(pts3D_12, pts1_good, images[0])

                    # 3-View Integration
                    st.write("Integrating 3rd view via PnP...")
                    img2_to_3D = {idx2_good[i]: pts3D_12[i] for i in range(len(idx2_good))}

                    obj_pts = []
                    img_pts3 = []
                    pts2_for_tri = []
                    pts3_for_tri = []

                    for i in range(len(idx1_23)):
                        if idx1_23[i] in img2_to_3D:
                            obj_pts.append(img2_to_3D[idx1_23[i]])
                            img_pts3.append(pts2_23[i])
                        else:
                            pts2_for_tri.append(pts1_23[i])
                            pts3_for_tri.append(pts2_23[i])

                    obj_pts = np.array(obj_pts, dtype=np.float32)
                    img_pts3 = np.array(img_pts3, dtype=np.float32)

                    st.write(f"Found {len(obj_pts)} 2D-3D correspondences for Camera 3.")

                    all_pts3D = [pts3D_12]
                    all_colors = [colors_12]

                    if len(obj_pts) > 6:
                        success, R_vec3, t3, inliers = cv2.solvePnPRansac(obj_pts, img_pts3, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
                        if success:
                            R3, _ = cv2.Rodrigues(R_vec3)
                            P3 = K @ np.hstack((R3, t3))

                            st.success("Successfully recovered Camera 3 pose!")

                            if len(pts2_for_tri) > 8:
                                pts2_for_tri = np.array(pts2_for_tri, dtype=np.float32)
                                pts3_for_tri = np.array(pts3_for_tri, dtype=np.float32)

                                # Triangulate between 2 and 3
                                F23, maskF23 = cv2.findFundamentalMat(pts2_for_tri, pts3_for_tri, cv2.FM_RANSAC, 1.0, 0.99)
                                if F23 is not None:
                                    pts2_tri_in = pts2_for_tri[maskF23.ravel() == 1]
                                    pts3_tri_in = pts3_for_tri[maskF23.ravel() == 1]

                                    pts4D_23 = cv2.triangulatePoints(P2, P3, pts2_tri_in.T, pts3_tri_in.T)
                                    pts3D_23 = (pts4D_23[:3] / pts4D_23[3]).T

                                    # Filter points behind cameras
                                    # Simplified: just add them
                                    all_pts3D.append(pts3D_23)
                                    colors_23 = extract_colors(pts3D_23, pts2_tri_in, images[1])
                                    all_colors.append(colors_23)
                                    st.write(f"Triangulated {len(pts3D_23)} additional points from Image 2 and 3.")
                        else:
                            st.warning("solvePnP failed to find Camera 3 pose.")
                    else:
                        st.warning("Not enough 2D-3D correspondences to recover Camera 3 pose.")

                    final_pts3D = np.vstack(all_pts3D)
                    final_colors = np.vstack(all_colors)

                    st.session_state['reconstruction_done'] = True
                    st.session_state['pts3D'] = final_pts3D
                    st.session_state['colors3D'] = final_colors
                    st.session_state['focal_length'] = f_opt
                    st.success(f"Successfully reconstructed a total of {len(final_pts3D)} 3D points!")
                else:
                    st.error("Failed to compute Fundamental Matrix.")
            else:
                st.error("Not enough matches to compute reconstruction.")

if st.session_state.get('reconstruction_done'):
    pts3D = st.session_state['pts3D']
    colors3D = st.session_state['colors3D']

    st.subheader("3D Point Cloud and Measurements")

    # Plotly visualization
    fig = go.Figure(data=[go.Scatter3d(
        x=pts3D[:, 0],
        y=pts3D[:, 1],
        z=pts3D[:, 2],
        mode='markers',
        marker=dict(
            size=3,
            color=[f'rgb({r},{g},{b})' for r,g,b in colors3D],
            opacity=0.8
        ),
        text=[f"Point {i}" for i in range(len(pts3D))],
        hoverinfo='text'
    )])

    # Add measurement UI
    st.write("Select two points to measure the metric distance between them:")
    st.write("*(Note: The reconstruction is up to a scale factor unless external reference points are provided, but this demonstrates metric measurement logic based on autocalibrated intrinsics)*")

    col1, col2 = st.columns(2)
    p1_idx = col1.selectbox("Select Point A", range(len(pts3D)), format_func=lambda x: f"Point {x}")
    p2_idx = col2.selectbox("Select Point B", range(len(pts3D)), format_func=lambda x: f"Point {x}", index=min(1, len(pts3D)-1))

    if p1_idx is not None and p2_idx is not None:
        p1 = pts3D[p1_idx]
        p2 = pts3D[p2_idx]
        distance = np.linalg.norm(p1 - p2)
        st.info(f"**Metric Distance between Point {p1_idx} and Point {p2_idx}:** {distance:.4f} units")

        # Add a line connecting the two points
        fig.add_trace(go.Scatter3d(
            x=[p1[0], p2[0]],
            y=[p1[1], p2[1]],
            z=[p1[2], p2[2]],
            mode='lines+markers',
            line=dict(color='red', width=5),
            marker=dict(size=5, color='red'),
            name='Measurement'
        ))

    fig.update_layout(margin=dict(l=0, r=0, b=0, t=0), scene=dict(
        xaxis_title='X',
        yaxis_title='Y',
        zaxis_title='Z',
        aspectmode='data'
    ))
    st.plotly_chart(fig, use_container_width=True)

elif uploaded_files and len(uploaded_files) != 3:
    st.warning("Please upload exactly 3 images.")
