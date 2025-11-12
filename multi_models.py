# multi_models_fixed2.py
"""
Multi-model ModernGL OBJ Viewer (pygame + ModernGL + pyrr + numpy)

Fixes: ensure correct vertex buffer layout (stride) when shader has no in_texcoord.
Edit MODELS at top to set filepaths, offsets, rotations.
"""

import os
import sys
import math
import numpy as np
import pygame
from pygame.locals import *
import moderngl
from pyrr import Matrix44, Vector3
from PIL import Image

# -------------------------
# EDIT THIS: set models and offsets here
MODELS = [
    {
        'name': 'turbine',
        'path': os.path.join("models", "38-eolic-obj", "EolicOBJ.obj"),
        'offset': (0.0, 0.0, 0.0),
        'rot_y': 0.0,
        'rot_x': 0.0,
        'rot_z': 0.0,
    },
    {
        'name': 'turbine',
        'path': os.path.join("models", "38-eolic-obj", "EolicOBJ.obj"),
        'offset': (-0.6, 0.0, 0.0),
        'rot_y': 0.0,
        'rot_x': 0.0,
        'rot_z': 0.0,
    },
    {
        'name': 'solar_panels',
        'path': os.path.join(
            "models",
            "Solar_Panels_V1_L3.123cc8f890de-f0dc-4416-91ba-2d06cafb9a74",
            "Solar_Panels_V1_L3.123cc8f890de-f0dc-4416-91ba-2d06cafb9a74",
            "10781_Solar-Panels_V1.obj"
        ),
        'offset': (2.5, 0.0, 0.0),
        'rot_y': 0.0,
        'rot_x': 60.0,
        'rot_z': 0.0,
    },
    {
        'name': 'powerplant',
        'path': os.path.join(
            "models",
            "nuclear-power-plant",
            "ImageToStl.com_aes",
            "aes.obj"
        ),
        'offset': (5, 0.0, 0.0),
        'rot_y': 0.0,
        'rot_x': 90.0,
        'rot_z': 0.0,
    },    {
        'name': 'Coal Power Plant',
        'path': os.path.join(
            "models",
            "Thermal",
            "ImageToStl.com_coal_power_station",
            "coal_power_station.obj"
        ),
        'offset': (7.5, 0.0, 0.0),
        'rot_y': 0.0,
        'rot_x': 0.0,
        'rot_z': 0.0,
    },
    {
        'name': 'HydroElectricity',
        'path': os.path.join(
            "models",
            "gravity-dam",
            "USACE-3D-22-002-dam.obj"
        ),
        'offset': (10.0, 0.0, 0.0),
        'rot_y': 0.0,
        'rot_x': 90.0,
        'rot_z': 0.0,
    },

]
# -------------------------

class MTLLoader:
    def __init__(self, filepath):
        self.materials = {}
        if os.path.exists(filepath):
            self.load_mtl(filepath)
    
    def load_mtl(self, filepath):
        current_mat = None
        basedir = os.path.dirname(filepath)
        
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                if line.startswith('newmtl '):
                    mat_name = line.split()[1]
                    current_mat = {
                        'name': mat_name,
                        'Ka': [1.0, 1.0, 1.0],  # ambient
                        'Kd': [0.8, 0.8, 0.8],  # diffuse
                        'Ks': [0.5, 0.5, 0.5],  # specular
                        'map_Kd': None,
                    }
                    self.materials[mat_name] = current_mat
                elif current_mat:
                    if line.startswith('Kd '):
                        parts = line.split()
                        current_mat['Kd'] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    elif line.startswith('Ka '):
                        parts = line.split()
                        current_mat['Ka'] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    elif line.startswith('Ks '):
                        parts = line.split()
                        current_mat['Ks'] = [float(parts[1]), float(parts[2]), float(parts[3])]
                    elif line.startswith('map_Kd '):
                        tex_path = line.split(None, 1)[1]
                        # Handle both forward and backslashes
                        tex_path = tex_path.replace('\\', os.sep).replace('/', os.sep)
                        full_path = os.path.join(basedir, tex_path)
                        if os.path.exists(full_path):
                            current_mat['map_Kd'] = full_path
                        else:
                            print(f"[MTL] Warning: texture not found: {full_path}")


class OBJLoader:
    def __init__(self, filepath):
        self.vertices = []
        self.texcoords = []
        self.normals = []
        self.faces = []
        self.materials = {}
        self.current_material = None
        self.load_obj(filepath)

    def load_obj(self, filepath):
        basedir = os.path.dirname(filepath)
        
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
                    # ignore extra components if present
                    self.texcoords.append([float(parts[1]), float(parts[2])])
                elif line.startswith('vn '):
                    parts = line.split()
                    self.normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('mtllib '):
                    mtl_file = line.split(None, 1)[1]
                    mtl_path = os.path.join(basedir, mtl_file)
                    mtl_loader = MTLLoader(mtl_path)
                    self.materials.update(mtl_loader.materials)
                    print(f"[OBJ] Loaded {len(mtl_loader.materials)} materials from {mtl_file}")
                elif line.startswith('usemtl '):
                    mat_name = line.split()[1]
                    self.current_material = mat_name
                elif line.startswith('f '):
                    parts = line.split()[1:]
                    face = []
                    for p in parts:
                        vals = p.split('/')
                        v_idx = int(vals[0]) - 1 if vals[0] else None
                        vt_idx = int(vals[1]) - 1 if len(vals) > 1 and vals[1] else None
                        vn_idx = int(vals[2]) - 1 if len(vals) > 2 and vals[2] else None
                        face.append((v_idx, vt_idx, vn_idx))
                    self.faces.append((face, self.current_material))

    def get_vertex_data_by_material(self):
        """Return dict of {material_name: numpy float32 array} for pos(3), normal(3), tex(2), color(3) per vertex"""
        if not self.normals:
            self.normals = [[0.0, 1.0, 0.0]]
        if not self.texcoords:
            self.texcoords = [[0.0, 0.0]]

        material_data = {}
        
        for face_data in self.faces:
            face, mat_name = face_data
            if len(face) < 3:
                continue
            
            # Get material color (default white if no material)
            if mat_name and mat_name in self.materials:
                mat_color = self.materials[mat_name]['Kd']
            else:
                mat_color = [0.8, 0.8, 0.8]
            
            if mat_name not in material_data:
                material_data[mat_name] = []
            
            for i in range(1, len(face) - 1):
                tri = (face[0], face[i], face[i+1])
                for (v_idx, vt_idx, vn_idx) in tri:
                    pos = self.vertices[v_idx] if (v_idx is not None and 0 <= v_idx < len(self.vertices)) else [0.0, 0.0, 0.0]
                    nrm = self.normals[vn_idx] if (vn_idx is not None and 0 <= vn_idx < len(self.normals)) else [0.0, 1.0, 0.0]
                    tex = self.texcoords[vt_idx] if (vt_idx is not None and 0 <= vt_idx < len(self.texcoords)) else [0.0, 0.0]
                    material_data[mat_name].extend(pos)
                    material_data[mat_name].extend(nrm)
                    material_data[mat_name].extend(tex)
                    material_data[mat_name].extend(mat_color)
        
        # Convert to numpy arrays
        result = {}
        for mat_name, data in material_data.items():
            if data:
                result[mat_name] = np.array(data, dtype='f4')
            else:
                result[mat_name] = np.zeros((0,), dtype='f4')
        
        return result


class ModelInstance:
    def __init__(self, ctx, prog, config):
        self.ctx = ctx
        self.prog = prog
        self.config = config
        self.path = config['path']
        self.offset = tuple(config.get('offset', (0.0, 0.0, 0.0)))
        self.rot_y = float(config.get('rot_y', 0.0))
        self.rot_z = float(config.get('rot_z', 0.0))
        self.rot_x = float(config.get('rot_x', 0.0))
        self.material_parts = []  # list of (vao, vertex_count, material_name, texture)
        self.textures = {}  # dict of{texture_path: moderngl.Texture}
        self.model_matrix = Matrix44.identity(dtype='f4')
        self.loaded = False
        self.load()

    def load(self):
        # release previous resources
        try:
            for item in self.material_parts:
                vao = item[0]
                if vao is not None:
                    vao.release()
            self.material_parts.clear()
            for tex in self.textures.values():
                if tex is not None:
                    tex.release()
            self.textures.clear()
        except Exception:
            pass

        if not os.path.exists(self.path):
            print(f"[ModelInstance] Warning: path not found: {self.path}")
            self.loaded = False
            return

        loader = OBJLoader(self.path)
        material_buffers = loader.get_vertex_data_by_material()
        
        if not material_buffers:
            print(f"[ModelInstance] Warning: no vertex data in: {self.path}")
            self.loaded = False
            return

        # Load textures for materials that have them
        for mat_name, mat_data in loader.materials.items():
            tex_path = mat_data.get('map_Kd')
            if tex_path and tex_path not in self.textures:
                try:
                    img = Image.open(tex_path).convert('RGB')
                    img = img.transpose(Image.FLIP_TOP_BOTTOM)
                    texture = self.ctx.texture(img.size, 3, img.tobytes())
                    texture.build_mipmaps()
                    self.textures[tex_path] = texture
                    print(f"[ModelInstance] Loaded texture: {os.path.basename(tex_path)}")
                except Exception as e:
                    print(f"[ModelInstance] Failed to load texture {tex_path}: {e}")
                    self.textures[tex_path] = None

        # Create VAO for each material
        total_verts = 0
        for mat_name, data in material_buffers.items():
            if data.size == 0:
                continue
            
            # Get texture for this material
            mat_texture = None
            if mat_name and mat_name in loader.materials:
                tex_path = loader.materials[mat_name].get('map_Kd')
                if tex_path and tex_path in self.textures:
                    mat_texture = self.textures[tex_path]
            
            # data layout: pos(3) + normal(3) + tex(2) + color(3) = 11 floats per vertex
            full_verts = data.reshape(-1, 11)
            vertex_count = full_verts.shape[0]
            total_verts += vertex_count
            
            try:
                vbo = self.ctx.buffer(data.tobytes())
                vao = self.ctx.simple_vertex_array(
                    self.prog, vbo, 
                    'in_position', 'in_normal', 'in_texcoord', 'in_color'
                )
                self.material_parts.append((vao, vertex_count, mat_name, mat_texture))
                print(f"[ModelInstance] Created VAO for material '{mat_name}': {vertex_count} vertices, texture={mat_texture is not None}")
            except KeyError as e:
                # Shader doesn't have all attributes - try without in_texcoord
                print(f"[ModelInstance] Shader missing attribute: {e}, trying compact buffer")
                # Extract pos(3) + norm(3) + color(3), skipping tex(2) at columns 6-7
                compact_verts = np.hstack([
                    full_verts[:, 0:6],   # pos(3) + norm(3)
                    full_verts[:, 8:11]   # color(3), skip tex at 6:8
                ]).astype('f4')
                compact = compact_verts.tobytes()
                try:
                    if 'vbo' in locals():
                        vbo.release()
                except:
                    pass
                vbo = self.ctx.buffer(compact)
                vao = self.ctx.simple_vertex_array(
                    self.prog, vbo,
                    'in_position', 'in_normal', 'in_color'
                )
                self.material_parts.append((vao, vertex_count, mat_name, mat_texture))
                print(f"[ModelInstance] Created compact VAO for material '{mat_name}': {vertex_count} vertices")

        if total_verts == 0:
            print(f"[ModelInstance] Warning: no vertices loaded from: {self.path}")
            self.loaded = False
            return        # compute center & scale
        if len(loader.vertices) > 0:
            verts_arr = np.array(loader.vertices, dtype='f4')
            min_p = verts_arr.min(axis=0)
            max_p = verts_arr.max(axis=0)
            center = (min_p + max_p) * 0.5
            extents = max_p - min_p
            max_extent = max(extents.max(), 1e-6)
            scale = 1.8 / max_extent
        else:
            center = np.array([0.0, 0.0, 0.0], dtype='f4')
            scale = 1.0

        T_center = Matrix44.from_translation(-center)
        S = Matrix44.from_scale(Vector3([scale]*3))
        Rx=Matrix44.from_x_rotation(np.radians(self.rot_x))
        Ry=Matrix44.from_y_rotation(np.radians(self.rot_y))
        Rz=Matrix44.from_z_rotation(np.radians(self.rot_z))
        
        rot = Rz*Ry*Rx
        T_offset = Matrix44.from_translation(Vector3(self.offset))
        self.model_matrix = (T_offset * S * rot * T_center).astype('f4')

        self.loaded = True
        print(f"[ModelInstance] Loaded '{self.path}' : {total_verts} total verts, {len(self.material_parts)} materials, offset={self.offset}, rot_y={self.rot_y}")

    def render(self):
        if not self.loaded:
            return
        self.prog['model'].write(self.model_matrix.astype('f4').tobytes())
        for vao, vertex_count, mat_name, mat_texture in self.material_parts:
            # Bind texture if available
            if mat_texture is not None:
                mat_texture.use(0)
                self.prog['use_texture'].value = True
            else:
                self.prog['use_texture'].value = False
            vao.render(mode=moderngl.TRIANGLES)


class MultiModelViewer:
    def __init__(self, model_configs):
        pygame.init()
        self.window_size = (1280, 720)
        pygame.display.set_mode(self.window_size, DOUBLEBUF | OPENGL | RESIZABLE)
        pygame.display.set_caption("Multi Model Viewer - ModernGL")

        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)

        # shader program (shared across models)
        self.prog = self.ctx.program(
            vertex_shader="""
                #version 330
                uniform mat4 model;
                uniform mat4 view;
                uniform mat4 projection;

                in vec3 in_position;
                in vec3 in_normal;
                in vec2 in_texcoord;
                in vec3 in_color;

                out vec3 v_normal;
                out vec3 v_world_pos;
                out vec3 v_color;
                out vec2 v_texcoord;

                void main() {
                    vec4 world_pos = model * vec4(in_position, 1.0);
                    gl_Position = projection * view * world_pos;
                    v_world_pos = world_pos.xyz;
                    v_normal = mat3(model) * in_normal;
                    v_color = in_color;
                    v_texcoord = in_texcoord;
                }
            """,
            fragment_shader="""
                #version 330
                in vec3 v_normal;
                in vec3 v_world_pos;
                in vec3 v_color;
                in vec2 v_texcoord;

                uniform vec3 light_pos;
                uniform vec3 camera_pos;
                uniform bool use_texture;
                uniform sampler2D tex;

                out vec4 f_color;

                void main() {
                    vec3 N = normalize(v_normal);
                    vec3 L = normalize(light_pos - v_world_pos);
                    float diff = max(dot(N, L), 0.0);
                    vec3 V = normalize(camera_pos - v_world_pos);
                    vec3 R = reflect(-L, N);
                    float spec = pow(max(dot(V, R), 0.0), 24.0);
                    float ambient = 0.25;
                    
                    vec3 base_color;
                    if (use_texture) {
                        base_color = texture(tex, v_texcoord).rgb;
                    } else {
                        base_color = v_color;
                    }
                    
                    vec3 color = base_color * (ambient + 0.7 * diff) + vec3(1.0) * spec * 0.35;
                    f_color = vec4(color, 1.0);
                }
            """
        )

        # create model instances
        self.models = []
        for cfg in model_configs:
            m = ModelInstance(self.ctx, self.prog, cfg)
            self.models.append(m)

        # camera params
        self.camera_distance = 4.5
        self.camera_pitch = 30.0
        self.camera_yaw = 0.0
        self.camera_pan_x = 0.0
        self.camera_pan_y = 0.0

        # input state
        self.left_mouse = False
        self.right_mouse = False
        self.last_mouse = (0, 0)

        self.ctx.viewport = (0, 0, self.window_size[0], self.window_size[1])
        self.prog['light_pos'].value = (10.0, 10.0, 10.0)

        self.clock = pygame.time.Clock()
        self.running = True

    def reload_models(self):
        for m in self.models:
            m.load()

    def reset_camera(self):
        self.camera_distance = 4.5
        self.camera_pitch = 30.0
        self.camera_yaw = 0.0
        self.camera_pan_x = 0.0
        self.camera_pan_y = 0.0

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == QUIT:
                self.running = False
            elif event.type == VIDEORESIZE:
                w, h = event.w, event.h
                self.window_size = (w, h)
                pygame.display.set_mode(self.window_size, DOUBLEBUF | OPENGL | RESIZABLE)
                self.ctx.viewport = (0, 0, w, h)
            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1:
                    self.left_mouse = True
                    self.last_mouse = event.pos
                elif event.button == 3:
                    self.right_mouse = True
                    self.last_mouse = event.pos
                elif event.button == 4:
                    self.camera_distance *= 0.9
                    self.camera_distance = max(0.05, min(500.0, self.camera_distance))
                elif event.button == 5:
                    self.camera_distance *= 1.1
                    self.camera_distance = max(0.05, min(500.0, self.camera_distance))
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
                    self.camera_yaw += dx * 0.3
                    self.camera_pitch += dy * 0.3
                    self.camera_pitch = max(-89.9, min(89.9, self.camera_pitch))
                    self.last_mouse = event.pos
                elif self.right_mouse:
                    x, y = event.pos
                    lx, ly = self.last_mouse
                    dx = x - lx
                    dy = y - ly
                    pan_speed = 0.002 * max(1.0, self.camera_distance)
                    self.camera_pan_x += (-dx * pan_speed)
                    self.camera_pan_y += (dy * pan_speed)
                    self.last_mouse = event.pos
            elif event.type == MOUSEWHEEL:
                if event.y > 0:
                    self.camera_distance *= 0.9
                else:
                    self.camera_distance *= 1.1
                self.camera_distance = max(0.05, min(500.0, self.camera_distance))
            elif event.type == KEYDOWN:
                if event.key == K_r:
                    self.reset_camera()
                elif event.key == K_l:
                    print("[Viewer] Reloading models...")
                    self.reload_models()
                elif event.key == K_ESCAPE:
                    self.running = False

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
        pitch = math.radians(self.camera_pitch)
        yaw = math.radians(self.camera_yaw)
        cp = math.cos(pitch)
        sp = math.sin(pitch)
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        dir_x = sy * cp
        dir_y = sp
        dir_z = cy * cp
        target = Vector3([self.camera_pan_x, self.camera_pan_y, 0.0])
        eye = target + Vector3([dir_x, dir_y, dir_z]) * self.camera_distance
        return eye, target

    def render(self):
        self.ctx.clear(0.08, 0.08, 0.10)
        w, h = self.window_size
        aspect = max(0.0001, float(w) / float(max(1, h)))
        projection = Matrix44.perspective_projection(45.0, aspect, 0.1, 2000.0)
        eye, target = self.compute_camera()
        view = Matrix44.look_at(eye, target, Vector3([0.0, 1.0, 0.0]))

        # common uniforms
        self.prog['view'].write(view.astype('f4').tobytes())
        self.prog['projection'].write(projection.astype('f4').tobytes())
        self.prog['light_pos'].value = (10.0, 10.0, 10.0)
        self.prog['camera_pos'].value = tuple(eye)

        for m in self.models:
            m.render()

        pygame.display.flip()

    def run(self):
        print("\n=== Controls ===")
        print("Left mouse drag: rotate (orbit)")
        print("Right mouse drag: pan")
        print("Mouse wheel / scroll: zoom")
        print("W/A/S/D: pan camera")
        print("R: reset camera")
        print("L: reload models (re-reads the same paths currently loaded)")
        print("ESC: exit")
        print("=================\n")

        for i, m in enumerate(self.models):
            print(f"Model[{i}] path='{m.path}', offset={m.offset}, loaded={m.loaded}")

        while self.running:
            self.handle_events()
            self.render()
            self.clock.tick(60)
            fps = self.clock.get_fps()
            pygame.display.set_caption(f"Multi Model Viewer - {fps:.0f} FPS")

        pygame.quit()


def main():
    args = sys.argv[1:]
    model_configs = []
    for i, cfg in enumerate(MODELS):
        newcfg = dict(cfg)
        if i < len(args):
            newcfg['path'] = args[i]
        model_configs.append(newcfg)

    viewer = MultiModelViewer(model_configs)
    viewer.run()


if __name__ == "__main__":
    main()
