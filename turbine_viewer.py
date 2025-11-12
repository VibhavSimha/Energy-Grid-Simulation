"""
turbine_viewer_fixed.py

Simple ModernGL OBJ Viewer (pygame + ModernGL + pyrr + numpy)

Controls:
 - Left mouse drag: rotate (orbit)
 - Right mouse drag: pan
 - Mouse wheel / scroll: zoom in/out
 - W/A/S/D: pan camera
 - R: reset camera
 - ESC: quit

Notes:
 - The model is centered and scaled automatically.
 - If the model faces wrong direction, tweak self.model_rot_y (-90 / 0 / 90).
"""

import os
import sys
import math
import numpy as np
import pygame
from pygame.locals import *
import moderngl
from pyrr import Matrix44, Vector3


class OBJLoader:
    """Simple OBJ loader (positions, texcoords, normals, triangulates faces)"""

    def __init__(self, filepath):
        self.vertices = []
        self.texcoords = []
        self.normals = []
        self.faces = []
        self.load_obj(filepath)

    def load_obj(self, filepath):
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if line.startswith('v '):
                    parts = line.split()
                    self.vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('vt '):
                    parts = line.split()
                    self.texcoords.append([float(parts[1]), float(parts[2])])
                elif line.startswith('vn '):
                    parts = line.split()
                    self.normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('f '):
                    parts = line.split()[1:]
                    face = []
                    for p in parts:
                        # v, v/vt, v//vn, v/vt/vn
                        vals = p.split('/')
                        v_idx = int(vals[0]) - 1 if vals[0] else None
                        vt_idx = int(vals[1]) - 1 if len(vals) > 1 and vals[1] else None
                        vn_idx = int(vals[2]) - 1 if len(vals) > 2 and vals[2] else None
                        face.append((v_idx, vt_idx, vn_idx))
                    self.faces.append(face)

    def get_vertex_data(self):
        """Return numpy float32 array: [pos(3), normal(3), tex(2)] per vertex (triangulated)"""
        # If no normals or texcoords present, provide defaults
        if not self.normals:
            self.normals = [[0.0, 1.0, 0.0]]
        if not self.texcoords:
            self.texcoords = [[0.0, 0.0]]

        out = []
        for face in self.faces:
            # triangulate (fan)
            if len(face) < 3:
                continue
            for i in range(1, len(face) - 1):
                tri = (face[0], face[i], face[i + 1])
                for (v_idx, vt_idx, vn_idx) in tri:
                    # safe indexing: if index is None or out of range, fallback to zero
                    pos = self.vertices[v_idx] if (v_idx is not None and 0 <= v_idx < len(self.vertices)) else [0.0, 0.0, 0.0]
                    nrm = self.normals[vn_idx] if (vn_idx is not None and 0 <= vn_idx < len(self.normals)) else [0.0, 1.0, 0.0]
                    tex = self.texcoords[vt_idx] if (vt_idx is not None and 0 <= vt_idx < len(self.texcoords)) else [0.0, 0.0]
                    out.extend(pos)
                    out.extend(nrm)
                    out.extend(tex)
        if not out:
            return np.zeros((0,), dtype='f4')
        return np.array(out, dtype='f4')


class TurbineViewer:
    def __init__(self, obj_path):
        # initialize pygame + window
        pygame.init()
        self.window_size = (1280, 720)
        # allow resizing so viewport updates nicely
        pygame.display.set_mode(self.window_size, DOUBLEBUF | OPENGL | RESIZABLE)
        pygame.display.set_caption("Wind Turbine Viewer - ModernGL")

        # create ModernGL context (uses the current GL context created by pygame)
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)

        # load model
        if not os.path.exists(obj_path):
            raise FileNotFoundError(f"OBJ not found: {obj_path}")
        print("Loading OBJ:", obj_path)
        loader = OBJLoader(obj_path)
        vertex_data = loader.get_vertex_data()
        if vertex_data.size == 0:
            raise RuntimeError("No vertex data found in OBJ.")

        # vertex layout: 3 pos, 3 normal, 2 tex -> 8 floats
        self.vertex_count = vertex_data.size // 8
        print(f"Loaded {self.vertex_count} vertices (triangles)")

        # compute model center & scale
        if len(loader.vertices) > 0:
            verts_arr = np.array(loader.vertices, dtype='f4')
            min_p = verts_arr.min(axis=0)
            max_p = verts_arr.max(axis=0)
            center = (min_p + max_p) * 0.5
            extents = max_p - min_p
            max_extent = max(extents.max(), 1e-6)
            scale = 1.8 / max_extent  # scale factor so largest dimension ~1.8 units
        else:
            center = np.array([0.0, 0.0, 0.0], dtype='f4')
            scale = 1.0

        self.model_center = center.astype('f4')
        self.model_scale = float(scale)

        print(f"Model center: {self.model_center}, scale: {self.model_scale}")

        # shader program
        self.prog = self.ctx.program(
            vertex_shader="""
                #version 330
                uniform mat4 model;
                uniform mat4 view;
                uniform mat4 projection;

                in vec3 in_position;
                in vec3 in_normal;
                in vec2 in_texcoord;

                out vec3 v_normal;
                out vec3 v_world_pos;
                out vec2 v_texcoord;

                void main() {
                    vec4 world_pos = model * vec4(in_position, 1.0);
                    gl_Position = projection * view * world_pos;
                    v_world_pos = world_pos.xyz;
                    v_normal = mat3(model) * in_normal;
                    v_texcoord = in_texcoord;
                }
            """,
            fragment_shader="""
                #version 330
                in vec3 v_normal;
                in vec3 v_world_pos;
                in vec2 v_texcoord;

                uniform vec3 light_pos;
                uniform vec3 camera_pos;

                out vec4 f_color;

                void main() {
                    vec3 N = normalize(v_normal);
                    vec3 L = normalize(light_pos - v_world_pos);
                    float diff = max(dot(N, L), 0.0);

                    vec3 V = normalize(camera_pos - v_world_pos);
                    vec3 R = reflect(-L, N);
                    float spec = pow(max(dot(V, R), 0.0), 32.0);

                    float ambient = 0.25;
                    vec3 base = vec3(0.85, 0.85, 0.88);

                    vec3 color = base * (ambient + 0.7 * diff) + vec3(1.0) * spec * 0.4;
                    f_color = vec4(color, 1.0);
                }
            """
        )

        # create vbo & vao
        self.vbo = self.ctx.buffer(vertex_data.tobytes())
        # note: attribute order matches shader: in_position (3), in_normal (3), in_texcoord (2)
        self.vao = self.ctx.simple_vertex_array(self.prog, self.vbo, 'in_position', 'in_normal', 'in_texcoord')

        # model orientation tweak (if your turbine faces wrong way)
        self.model_rot_y = -90.0  # try -90 / 0 / 90 depending on OBJ axes
        rot = Matrix44.from_y_rotation(np.radians(self.model_rot_y))
        S = Matrix44.from_scale(Vector3([self.model_scale] * 3))
        T = Matrix44.from_translation(-self.model_center)
        # scale -> rotate -> translate
        self.model_matrix = (S * rot * T).astype('f4')

        # camera params (spherical)
        self.camera_distance = 3.5
        self.camera_pitch = 30.0   # degrees; positive looks down onto model
        self.camera_yaw = 0.0      # degrees
        self.camera_pan_x = 0.0
        self.camera_pan_y = 0.0

        # input state
        self.left_mouse = False
        self.right_mouse = False
        self.last_mouse = (0, 0)

        # viewport
        self.ctx.viewport = (0, 0, self.window_size[0], self.window_size[1])

        # uniforms initial
        self.prog['light_pos'].value = (10.0, 10.0, 10.0)
        # camera_pos set each frame

        # run state
        self.clock = pygame.time.Clock()
        self.running = True

    def reset_camera(self):
        self.camera_distance = 3.5
        self.camera_pitch = 30.0
        self.camera_yaw = 0.0
        self.camera_pan_x = 0.0
        self.camera_pan_y = 0.0

    def handle_events(self):
        # process events
        for event in pygame.event.get():
            if event.type == QUIT:
                self.running = False
            elif event.type == VIDEORESIZE:
                w, h = event.w, event.h
                self.window_size = (w, h)
                pygame.display.set_mode(self.window_size, DOUBLEBUF | OPENGL | RESIZABLE)
                # update viewport
                self.ctx.viewport = (0, 0, w, h)
            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1:
                    self.left_mouse = True
                    self.last_mouse = event.pos
                elif event.button == 3:
                    self.right_mouse = True
                    self.last_mouse = event.pos
                elif event.button == 4:
                    # scroll up (wheel) - zoom in
                    self.camera_distance *= 0.9
                    self.camera_distance = max(0.05, min(200.0, self.camera_distance))
                elif event.button == 5:
                    # scroll down - zoom out
                    self.camera_distance *= 1.1
                    self.camera_distance = max(0.05, min(200.0, self.camera_distance))
            elif event.type == MOUSEBUTTONUP:
                if event.button == 1:
                    self.left_mouse = False
                elif event.button == 3:
                    self.right_mouse = False
            elif event.type == MOUSEMOTION:
                if self.left_mouse:
                    x, y = event.pos
                    lx, ly = self.last_mouse
                    dx = x - lx
                    dy = y - ly
                    # rotate: yaw around Y (horizontal), pitch around X (vertical)
                    self.camera_yaw += dx * 0.3
                    self.camera_pitch += dy * 0.3
                    self.camera_pitch = max(-89.9, min(89.9, self.camera_pitch))
                    self.last_mouse = event.pos
                elif self.right_mouse:
                    x, y = event.pos
                    lx, ly = self.last_mouse
                    dx = x - lx
                    dy = y - ly
                    # pan in camera plane (scale with distance)
                    pan_speed = 0.002 * max(1.0, self.camera_distance)
                    # pan x along camera's right vector (derived from yaw)
                    yaw_rad = math.radians(self.camera_yaw)
                    right = Vector3([math.cos(yaw_rad), 0.0, -math.sin(yaw_rad)])
                    up = Vector3([0.0, 1.0, 0.0])
                    self.camera_pan_x += (-dx * pan_speed)  # simpler: directly in view-space units
                    self.camera_pan_y += (dy * pan_speed)
                    self.last_mouse = event.pos
            elif event.type == MOUSEWHEEL:
                # newer pygame: event.y positive up
                if event.y > 0:
                    self.camera_distance *= 0.9
                else:
                    self.camera_distance *= 1.1
                self.camera_distance = max(0.05, min(200.0, self.camera_distance))
            elif event.type == KEYDOWN:
                if event.key == K_r:
                    self.reset_camera()
                elif event.key == K_ESCAPE:
                    self.running = False

        # continuous keyboard state for panning
        keys = pygame.key.get_pressed()
        pan_speed = 0.02 * max(1.0, self.camera_distance)
        if keys[K_w]:
            self.camera_pan_y += pan_speed
        if keys[K_s]:
            self.camera_pan_y -= pan_speed
        if keys[K_a]:
            self.camera_pan_x -= pan_speed
        if keys[K_d]:
            self.camera_pan_x += pan_speed

    def compute_camera(self):
        # spherical -> cartesian
        pitch = math.radians(self.camera_pitch)
        yaw = math.radians(self.camera_yaw)

        cp = math.cos(pitch)
        sp = math.sin(pitch)
        cy = math.cos(yaw)
        sy = math.sin(yaw)

        # direction vector from target to camera (camera looks at target)
        dir_x = sy * cp
        dir_y = sp
        dir_z = cy * cp

        target = Vector3([self.camera_pan_x, self.camera_pan_y, 0.0])
        eye = target + Vector3([dir_x, dir_y, dir_z]) * self.camera_distance
        return eye, target

    def render(self):
        # clear
        self.ctx.clear(0.08, 0.08, 0.10)
        w, h = self.window_size
        aspect = max(0.0001, float(w) / float(max(1, h)))

        projection = Matrix44.perspective_projection(45.0, aspect, 0.1, 1000.0)

        # camera
        eye, target = self.compute_camera()
        view = Matrix44.look_at(eye, target, Vector3([0.0, 1.0, 0.0]))

        # set uniforms
        self.prog['model'].write(self.model_matrix.astype('f4').tobytes())
        self.prog['view'].write(view.astype('f4').tobytes())
        self.prog['projection'].write(projection.astype('f4').tobytes())
        self.prog['light_pos'].value = (10.0, 10.0, 10.0)
        # send eye as camera_pos
        self.prog['camera_pos'].value = tuple(eye)

        # draw
        self.vao.render(mode=moderngl.TRIANGLES)

        # swap
        pygame.display.flip()

    def run(self):
        print("\n=== Controls ===")
        print("Left mouse drag: rotate (orbit)")
        print("Right mouse drag: pan")
        print("Mouse wheel / scroll: zoom")
        print("W/A/S/D: pan camera")
        print("R: reset")
        print("ESC: exit")
        print("=================\n")

        while self.running:
            self.handle_events()
            self.render()
            self.clock.tick(60)
            fps = self.clock.get_fps()
            pygame.display.set_caption(f"Wind Turbine Viewer - {fps:.0f} FPS")

        pygame.quit()


def main():
    # update this path to your actual obj
    default_path = os.path.join("models", "38-eolic-obj", "EolicOBJ.obj")
    obj_path = default_path
    if len(sys.argv) > 1:
        obj_path = sys.argv[1]

    if not os.path.exists(obj_path):
        print(f"OBJ file not found: {obj_path}")
        print("Usage: python turbine_viewer_fixed.py [path/to/model.obj]")
        return

    viewer = TurbineViewer(obj_path)
    viewer.run()


if __name__ == "__main__":
    main()
