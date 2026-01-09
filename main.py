from PIL import Image
import numpy as np
import os
import cv2
import laspy
import pandas as pd
from geosat.cloud import PointCloud
from geosat.projection.camera import PanoramicCamera
from typing import List, Tuple, Dict
from ultralytics import YOLO

def load_point_cloud(laz_path: str) -> Tuple[np.ndarray, dict]:
    try:
        las = laspy.read(laz_path)
        points = np.vstack((las.x, las.y, las.z)).T
        header_info = {
            'x_offset': las.header.x_offset,
            'y_offset': las.header.y_offset,
            'z_offset': las.header.z_offset,
            'x_scale': las.header.x_scale,
            'y_scale': las.header.y_scale,
            'z_scale': las.header.z_scale
        }
        return points, header_info
    except Exception as e:
        print(f"Erreur lors du chargement du nuage de points depuis {laz_path}: {e}")
        return np.array([]), {}

def extract_angles(rotation: np.ndarray) -> Tuple[float, float, float]:
    omega = np.arctan2(rotation[2, 1], rotation[2, 2])
    phi = np.arctan2(-rotation[2, 0], np.linalg.norm(rotation[2, 1:]))
    kappa = np.arctan2(rotation[1, 0], rotation[0, 0])
    return omega, phi, kappa

def point_cloud_to_image(cloud_coords: np.ndarray, image_shape: Tuple[int, int], origin: Tuple[float, float, float], rotation_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cloud = PointCloud(cloud_coords)
    angles = extract_angles(rotation_matrix)
    camera = PanoramicCamera(image_shape, origin, angles)
    pixels, depths = camera.global_to_image(cloud.coords, np.uint32)
    return pixels, depths

def is_point_in_polygon(x, y, polygons):
    point = (x, y)
    for polygon in polygons:
        if cv2.pointPolygonTest(np.array(polygon, dtype=np.int32), point, False) >= 0:
            return True
    return False

def is_point_on_contour(x, y, polygons):
    point = (x, y)
    for polygon in polygons:
        if cv2.pointPolygonTest(np.array(polygon, np.int32), point, True) == 0:
            return True
    return False

def draw_polygons(image, masks):
    if masks is not None:
        for mask in masks:
            polygon = mask.xy[0]
            cv2.polylines(image, [np.array(polygon, np.int32)], isClosed=True, color=(255, 55, 200), thickness=5)
    return image

def infer(weights: str, images_folder: str, output_folder: str) -> Dict[str, List[List[Tuple[int, int]]]]:
    model = YOLO(weights)
    image_paths = [os.path.join(images_folder, img) for img in os.listdir(images_folder) if img.endswith(('.png', '.jpg', '.jpeg'))]
    results = model(image_paths)

    os.makedirs(output_folder, exist_ok=True)

    polygons = {}

    for result in results:
        img_name = os.path.basename(result.path)
        img_with_polygons = draw_polygons(result.orig_img.copy(), result.masks)

        if result.masks is not None:
            polygons[img_name] = []
            for mask in result.masks:
                polygon = mask.xy[0].tolist()
                polygons[img_name].append(polygon)
        
        output_img_path = os.path.join(output_folder, img_name)
        cv2.imwrite(output_img_path, img_with_polygons)

    return polygons

def process_points_on_contour(pixels, depths, cloud_coords, polygons):
    mirror_points = []
    for i, ((v, u), depth) in enumerate(zip(pixels, depths)):
        if is_point_on_contour(int(u), int(v), polygons):
            mirror_points.append(cloud_coords[i])
    return mirror_points

def save_mirror_points(mirror_points: np.ndarray, output_path: str, header_info: dict):
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.x_offset = header_info['x_offset']
    header.y_offset = header_info['y_offset']
    header.z_offset = header_info['z_offset']
    header.x_scale = header_info['x_scale']
    header.y_scale = header_info['y_scale']
    header.z_scale = header_info['z_scale']
    
    las = laspy.LasData(header)
    las.x = mirror_points[:, 0]
    las.y = mirror_points[:, 1]
    las.z = mirror_points[:, 2]
    las.write(output_path)
    print(f"Points miroirs sauvegardés dans {output_path}")

def load_scan_positions(csv_file: str) -> dict:
    scan_positions = {}
    df = pd.read_csv(csv_file, sep=';')
    for index, row in df.iterrows():
        laz_file = row.iloc[0] + '.laz'
        x, y, z = row.iloc[1], row.iloc[2], row.iloc[3]
        scan_positions[laz_file] = (x, y, z)
    return scan_positions

def process_points_inside_and_on_contour(pixels, cloud_coords, polygons, image_file):
    mirror_points = []
    # print(f"pixels: {pixels}")  # Add this line to inspect the structure of `pixels`
    for i, (v, u) in enumerate(pixels):
        # print(f"Processing pixel: ({v}, {u})")  # Add this line to inspect each pixel
        if is_point_in_polygon(int(u), int(v), polygons[image_file]):
            mirror_points.append(cloud_coords[i])
    return mirror_points

def is_point_in_polygon(x, y, polygons):
    point = (x, y)
    for polygon in polygons:
        if cv2.pointPolygonTest(np.array(polygon, dtype=np.int32), point, False) >= 0:
            return True
    return False

def point_in_polygon(cloud_coords: np.ndarray, image_shape: Tuple[int, int], origin: Tuple[float, float, float], rotation_matrix: np.ndarray, polygons: List[List[Tuple[int, int]]]) -> np.ndarray:
    cloud = PointCloud(cloud_coords)
    angles = extract_angles(rotation_matrix)
    camera = PanoramicCamera(image_shape, origin, angles)
    mirror_points = []

    for point_coords in cloud.coords:
        try:
            cloud.coords[0], cloud.coords[1], cloud.coords[2] = point_coords
            pixels, _ = camera.global_to_image(np.array([point_coords]), np.uint32)
            pixel = pixels[0]  # Extract single pixel coordinates

            if is_point_in_polygon(pixel[0], pixel[1], polygons):
                mirror_points.append(point_coords)
        except Exception as e:
            print(f"Error processing point_coords {point_coords}: {e}")
            continue

    return np.array(mirror_points)


def main():
    # laz_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\DS3\test\LAZ_test_yolo"
    # image_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\DS3\test\images"
    scan_positions_file = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\scan_positions.csv"
    output_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\SCRIPT\NEW\output"
    model_weights = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\yolo\geosat\yolo\Mirror_killer\mirror_killer40\weights\best.pt"

    laz_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\SCRIPT\NEW\laz"
    image_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\SCRIPT\NEW\im"

    os.makedirs(output_folder, exist_ok=True)

    scan_positions = load_scan_positions(scan_positions_file)
    laz_files = sorted(os.listdir(laz_folder))
    image_files = sorted(os.listdir(image_folder))

    polygons = infer(model_weights, image_folder, output_folder)

    for laz_file, image_file in zip(laz_files, image_files):
        laz_path = os.path.join(laz_folder, laz_file)
        image_path = os.path.join(image_folder, image_file)

        if not os.path.isfile(laz_path) or not os.path.isfile(image_path):
            continue

        image = Image.open(image_path)
        full_image = np.array(image)

        if laz_file not in scan_positions:
            print(f"Erreur: {laz_file} n'est pas trouvé dans {scan_positions_file}.")
            continue

        x, y, z = scan_positions[laz_file]
        origin = (x, y, z)
        rotation_matrix = np.zeros((3, 3))

        cloud_coords, header_info = load_point_cloud(laz_path)

        if cloud_coords.size == 0:
            print("Erreur lors du chargement du nuage de points.")
            continue

        if image_file not in polygons:
            print(f"Aucun polygone trouvé pour l'image {image_file}, passage à l'image suivante.")
            continue

        pixels, depths = point_cloud_to_image(cloud_coords, full_image.shape, origin, rotation_matrix)

        mirror_points = process_points_inside_and_on_contour(pixels, cloud_coords, polygons, image_file)

        if mirror_points:
            print(f"Points miroirs trouvés pour {laz_file}: {len(mirror_points)} points")
            output_path = os.path.join(output_folder, f"{os.path.splitext(laz_file)[0]}_output.laz")
            save_mirror_points(np.array(mirror_points), output_path, header_info)
        else:
            print(f"Aucun point miroir trouvé pour {laz_file}.")

if __name__ == "__main__":
    main()
