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
import matplotlib.pyplot as plt

DEBUG = False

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

def is_point_in_polygon(x: int, y: int, polygon: List[Tuple[int, int]]) -> bool:
    point = (int(y), int(x))
    dist = cv2.pointPolygonTest(np.array(polygon, dtype=np.int32), point, False)
    return dist >= 0
    # return cv2.pointPolygonTest(np.array(polygon, dtype=np.int32), point, False) >= 0

def point_in_polygon(cloud_coords: np.ndarray, image_shape: Tuple[int, int], origin: Tuple[float, float, float], rotation_matrix: np.ndarray, polygons: np.ndarray, image) -> np.ndarray:
    cloud = PointCloud(cloud_coords)
    angles = extract_angles(rotation_matrix)
    camera = PanoramicCamera(image_shape, origin, angles)
    pixels, depths = camera.global_to_image(cloud_coords)
    image = np.zeros(image_shape)
    image[tuple(pixels.T)] = depths
    plt.imshow(image)
    plt.show()
    mirror_points = []

    for point_coords in cloud_coords:
        try:
            pixels, _ = camera.global_to_image(np.array([point_coords]), np.uint32)           
            pixel_x, pixel_y = pixels[0]
            # print(f"3D point: {point_coords[0]} -> 2D pixel: {pixel[0]}")  

            for polygon_coords in polygons:
 
                if is_point_in_polygon(pixel_x, pixel_y, polygon_coords):
                    mirror_points.append(point_coords)
                    contour_image = image.copy()  # Create a copy of the image to draw contours on

                    if DEBUG:
                        cv2.drawContours(contour_image, [np.array(polygon_coords, dtype=np.int32)], -1, (0, 255, 255), 3)
                        cv2.circle(contour_image, (pixel_y, pixel_x), 3, (0,255,0),-1)
                        cv2.imshow("Contours", contour_image)
                        cv2.waitKey(0)
                    break

        except Exception as e:
            print(f"Error processing point_coords {point_coords}: {e}")
            continue

    return np.array(mirror_points)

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
                polygon = [(int(x), int(y)) for x, y in mask.xy[0].tolist()]
                polygons[img_name].append(polygon)
        
        output_img_path = os.path.join(output_folder, img_name)
        cv2.imwrite(output_img_path, img_with_polygons)

    return polygons

def save_mirror_points(mirror_points: np.ndarray, output_path: str, header_info: dict):
    if mirror_points.size == 0:
        print(f"Aucun point miroir à sauvegarder dans {output_path}.")
        return
    PointCloud(mirror_points).save(output_path)
    print(f"Points miroirs sauvegardés dans {output_path}")
    return
    # header = laspy.LasHeader(point_format=3, version="1.2")
    # header.x_offset = header_info['x_offset']
    # header.y_offset = header_info['y_offset']
    # header.z_offset = header_info['z_offset']
    # header.x_scale = header_info['x_scale']
    # header.y_scale = header_info['y_scale']
    # header.z_scale = header_info['z_scale']
    
    # las = laspy.LasData(header)
    # las.x = mirror_points[:, 0]
    # las.y = mirror_points[:, 1]
    # las.z = mirror_points[:, 2]
    # las.write(output_path)
    # print(f"Points miroirs sauvegardés dans {output_path}")

def load_scan_positions(csv_file: str) -> dict:
    scan_positions = {}
    df = pd.read_csv(csv_file, sep=';')
    for index, row in df.iterrows():
        laz_file = row.iloc[0] + '.laz'
        x, y, z = row.iloc[1], row.iloc[2], row.iloc[3]
        scan_positions[laz_file] = (x, y, z)
    return scan_positions

def save_point_cloud(points: np.ndarray, output_path: str, header_info: dict):
    header = laspy.LasHeader(point_format=3, version="1.2")
    header.x_offset = header_info['x_offset']
    header.y_offset = header_info['y_offset']
    header.z_offset = header_info['z_offset']
    header.x_scale = header_info['x_scale']
    header.y_scale = header_info['y_scale']
    header.z_scale = header_info['z_scale']

    las = laspy.LasData(header)
    las.x = points[:, 0]
    las.y = points[:, 1]
    las.z = points[:, 2]
    las.write(output_path)
    print(f"Nuage de points sauvegardé dans {output_path}")

def remove_duplicates(original_points: np.ndarray, mirror_points: np.ndarray) -> np.ndarray:
    original_set = set(map(tuple, original_points))
    mirror_set = set(map(tuple, mirror_points))
    unique_points = original_set - mirror_set
    return np.array(list(unique_points))

def main():
    scan_positions_file = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\scan_positions.csv"
    model_weights = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\yolo\geosat\yolo\Mirror_killer\mirror_killer40\weights\best.pt"
    laz_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\SCRIPT\NEW\laz"

    image_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\SCRIPT\NEW\im_intensity"
    output_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\SCRIPT\NEW\output"
    # image_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\SCRIPT\NEW\im_intensity_test"
    # output_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\SCRIPT\NEW\output_test"

    os.makedirs(output_folder, exist_ok=True)

    scan_positions = load_scan_positions(scan_positions_file)
    laz_files = sorted(os.listdir(laz_folder))
    image_files = sorted(os.listdir(image_folder))
    
    polygons = infer(model_weights, image_folder, output_folder)
    polygons_list = [polygon for polygons_list in polygons.values() for polygon in polygons_list]   

    for laz_file, image_file in zip(laz_files, image_files):
        laz_path = os.path.join(laz_folder, laz_file)
        image_path = os.path.join(image_folder, image_file)

        if not os.path.isfile(laz_path) or not os.path.isfile(image_path):
            continue

        image = Image.open(image_path)
        full_image = np.array(image)
        # print(f"dimension de l'image: {full_image.shape}")

        if laz_file not in scan_positions:
            print(f"Erreur: {laz_file} n'est pas trouvé dans {scan_positions_file}.")
            continue

        x, y, z = scan_positions[laz_file]
        origin = (x, y, z)
        rotation_matrix = np.eye(3)  

        cloud_coords, header_info = load_point_cloud(laz_path)

        if cloud_coords.size == 0:
            print("Erreur: Le nuage de points est vide ou n'a pas pu être chargé correctement.")
            continue

        if image_file not in polygons:
            print(f"Aucun polygone trouvé pour l'image {image_file}, passage à l'image suivante.")
            continue

        print(f"Traitement du fichier {laz_file} avec {len(cloud_coords)} points.")

        try:
            polygons = polygons[image_file]
            mirror_points = point_in_polygon(cloud_coords, full_image.shape, origin, rotation_matrix, polygons, full_image)       

            print(f"Points miroirs détectés: {len(mirror_points)}")

            if mirror_points.size == 0:
                print(f"Aucun point miroir trouvé pour le fichier {laz_file}.")
                continue

            output_mirror_points_path = os.path.join(output_folder, f"mirrors_{laz_file}")
            save_mirror_points(mirror_points, output_mirror_points_path, header_info)

        except Exception as e:
            print(f"Erreur lors du traitement de {laz_file}: {e}")
            continue

if __name__ == "__main__":
    main()
