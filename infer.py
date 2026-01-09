import os
import cv2
from ultralytics import YOLO
import numpy as np

def draw_polygons(image, masks):
    if masks is not None:
        for mask in masks:
            polygon = mask.xy[0]
            cv2.polylines(image, [np.array(polygon, np.int32)], isClosed=True, color=(255, 55, 200), thickness=5)
    return image

def infer(weights: str, images_folder: str, output_folder: str):
    model = YOLO(weights)
    results = model(images_folder)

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

if __name__ == '__main__':
    weights = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\yolo\geosat\yolo\Mirror_killer\mirror_killer40\weights\best.pt"
    # images_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\DS3\test\image" # tester une image
    images_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\DS3\test\images" # tester toutes les images
    # output_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\DS3\test\test_polygon_coord_to_pixel1"

    output_folder = r"C:\Users\s.klibi\Desktop\Tests\Mirror_Internship\DS3\test\TEST\t\inference"
    
    polygons = infer(weights, images_folder, output_folder)
    np.save(os.path.join(output_folder, 'polygons.npy'), polygons)
