import numpy as np
import cv2
import math as m
import random
import time
from numba import jit, njit
start_time = time.time()
width, height = 512, 512
image = np.zeros((height, width, 3), dtype=np.uint8)
depth_map = 9999*np.ones((height, width))

def clamp(n, min, max):
    if n < min:
        return min
    elif n > max:
        return max
    else:
        return n

# define el objeto a renderizar
def read_obj_faces(filename): 
    vertices = []
    faces = []

    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('v '):  # Vertex line
                parts = line.strip().split()
                x, y, z = map(float, parts[1:4])
                vertices.append(np.array([x, y, z]))
            elif line.startswith('f '):  # Face line
                parts = line.strip().split()[1:]
                # Each face element might look like "2//1", so split by "//" and get the vertex index (OBJ is 1-indexed)
                indices = [int(part.split('//')[0]) - 1 for part in parts]
                face = [vertices[i] for i in indices]
                faces.append(face)

    return faces


def rotate_point(point, theta_x, theta_y, theta_z):
    # Compute the rotation matrix
    cx, sx = np.cos(theta_x), np.sin(theta_x)
    cy, sy = np.cos(theta_y), np.sin(theta_y)
    cz, sz = np.cos(theta_z), np.sin(theta_z)

    Rx = np.array([
        [1, 0, 0],
        [0, cx, -sx],
        [0, sx, cx]
    ])

    Ry = np.array([
        [cy, 0, sy],
        [0, 1, 0],
        [-sy, 0, cy]
    ])

    Rz = np.array([
        [cz, -sz, 0],
        [sz, cz, 0],
        [0, 0, 1]
    ])

    # Combined rotation: Rz * Ry * Rx
    R = Rz @ Ry @ Rx

    # Apply the rotation
    return R @ point

def rotate_object(object, theta_x, theta_y, theta_z): 
    for i, face in enumerate(object):
        v1 = np.array([face[0][0],face[0][1],face[0][2]])
        v2 = np.array([face[1][0],face[1][1],face[1][2]])
        v3 = np.array([face[2][0],face[2][1],face[2][2]])
        v1 = rotate_point(v1, theta_x, theta_y, theta_z)
        v2 = rotate_point(v2, theta_x, theta_y, theta_z)
        v3 = rotate_point(v3, theta_x, theta_y, theta_z)
        object[i] = [v1,v2,v3]
    return object
       
def scale_object(object,scale):
    for i, face in enumerate(object):
        v1 = np.array([face[0][0],face[0][1],face[0][2]])
        v2 = np.array([face[1][0],face[1][1],face[1][2]])
        v3 = np.array([face[2][0],face[2][1],face[2][2]])
        v1 = scale*v1
        v2 = scale*v2
        v3 = scale*v3
        object[i] = [v1,v2,v3]
    return object

def move_object(object, vector):
    moved_object = object
    for i, face in enumerate(object):
        v1 = np.array([face[0][0],face[0][1],face[0][2]])
        v2 = np.array([face[1][0],face[1][1],face[1][2]])
        v3 = np.array([face[2][0],face[2][1],face[2][2]])
        v1 = v1 + vector
        v2 = v2 + vector
        v3 = v3 + vector
        moved_object[i] = [v1,v2,v3]
    return moved_object


#object = move_object(scale_object(rotate_object(object,30,30,30),0.1),np.array([0.5,0.5,0.5]))

# comprobar si x,y esta a la izquierda de la recta desde v1 a v2

def is_left(v1,v2,x,y):
    vector1 = v2 - v1
    vector2 = np.array([x - v1[0],y - v1[1]]) # crea los vectores para hacer el determinante
    det = vector1[0] * vector2[1] - vector1[1] * vector2[0]
    return det <= 0

# comprueba si esta en el triangulo

def is_in_triangle(x,y,v1,v2,v3): # comprueba si un pixel está en un triangulo
    return is_left(v1,v2,x,y) and is_left(v2,v3,x,y) and is_left(v3,v1,x,y)

def weight(v1,v2,x,y):
    vector1 = v2 - v1
    vector2 = np.array([x - v1[0],y - v1[1]]) # crea los vectores para hacer el determinante
    det = vector1[0] * vector2[1] - vector1[1] * vector2[0]
    w = det/2
    return w

    


# Define a function for pixel colour

def render_triangle(v1, v2, v3,color): # colorea todos los pixeles para colorear el triangulo (falta optimizar para que no recorra solo el bounding box de la cara)
    # Normalise coordinates
    FovConstant = .8 # constante de FOV
    for vertex in [v1,v2,v3]:
        if vertex[2] <= 0.01:
            vertex[2] = 0.01
    v1[0], v1[1] = FovConstant * v1[0] * width / v1[2] + width / 2, FovConstant * v1[1] * height / v1[2] + height / 2
    v2[0], v2[1] = FovConstant * v2[0] * width / v2[2] + width / 2, FovConstant * v2[1] * height / v2[2] + height / 2
    v3[0], v3[1] = FovConstant * v3[0] * width / v3[2] + width / 2, FovConstant * v3[1] * height / v3[2] + height / 2

    xMin, xMax = int(min(v1[0],v2[0],v3[0])) , int(max(v1[0],v2[0],v3[0])) # edges of the triangle
    yMin, yMax = int(min(v1[1],v2[1],v3[1])) , int(max(v1[1],v2[1],v3[1]))
    xMin, xMax = clamp(xMin-1,0,width), clamp(xMax+1,0,width)
    yMin, yMax = clamp(yMin-1,0,width), clamp(yMax+1,0,width)

    v1Flat = np.array([v1[0],v1[1]])   #versiones planas de los vectores 
    v2Flat = np.array([v2[0],v2[1]]) 
    v3Flat = np.array([v3[0],v3[1]]) 
    for y in range(yMin,yMax):
        for x in range(xMin,xMax):
            if is_in_triangle(x,y,v1Flat,v2Flat,v3Flat):
                total_triangle_area = weight(v2Flat,v3Flat,x,y) + weight(v3Flat,v1Flat,x,y) + weight(v1Flat,v2Flat,x,y)
                w1 = weight(v2Flat,v3Flat,x,y) / total_triangle_area
                w2 = weight(v3Flat,v1Flat,x,y) / total_triangle_area
                w3 = weight(v1Flat,v2Flat,x,y) / total_triangle_area
                depth = 1 / (w1 / v1[2] + w2 / v2[2] + w3 / v3[2])
                if depth <= depth_map[y,x]:
                    depth_map[y,x] = depth
                    image[height - y - 1, x] = color
            
# Display the image

def render_object(object,material):
    for face in object:
        v1 = np.array([face[0][0],face[0][1],face[0][2]]) 
        v2 = np.array([face[1][0],face[1][1],face[1][2]])
        v3 = np.array([face[2][0],face[2][1],face[2][2]]) 
        u1 = v2 - v1
        u2 = v3 - v1
        normal = np.cross(u1,u2) / np.linalg.norm(np.cross(u1,u2))
        light = np.array([1,1,-1])
        light = light / np.linalg.norm(light)
        light_index = max(np.dot(light,normal),.1)
        color = (material[0]*light_index,material[1]*light_index,material[2]*light_index)
        render_triangle(v1,v2,v3,color)


# here im just defining what objects from the folder are shown, where, and what colour.

#objects = [read_obj_faces("donut.obj"), read_obj_faces("icing.obj"), read_obj_faces("dots.obj")]
object = read_obj_faces("Models/monkey.obj")
color = [255, 200, 255]
object = scale_object(object,.4 )
object = rotate_object(object,-.2,3,0)
object = move_object(object,np.array([0,0,1]))
render_object(object,color)
cube = read_obj_faces("Models/cube.obj")
floor = [[np.array([-3.,0,-3.]),np.array([-3.,0,3.]),np.array([3.,0,3.])],[np.array([-3.,0,-3.]),np.array([3.,0,3.]),np.array([3.,0,-3.])]]
donut = read_obj_faces("Models/donut.obj")
donut = scale_object(donut,4)
donut = move_object(donut,np.array([.5,-.5,1]))
render_object(donut,color)
floor = move_object(floor,np.array([0,-1,2]))
monkey2 = move_object(object,np.array([-1,-.3,1]))
render_object(floor,[255, 255, 255])
render_object(monkey2,[100, 100, 255])
cv2.imshow('Pattern', image)
#cv2.imshow("Depth",depth_map)
cv2.waitKey(0)
cv2.destroyAllWindows()
