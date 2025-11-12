"""
Simple ModernGL OBJ Viewer for Wind Turbine
Features:
- Mouse controls (drag to rotate, scroll to zoom)
- Keyboard controls (WASD for panning, R to reset)
- Optimized for RTX 3050ti
"""

import moderngl
import numpy as np
import pygame
from pygame.locals import *
from pyrr import Matrix44, Vector3
import os


class OBJLoader:
    """Simple OBJ file loader"""
    
    def __init__(self, filepath):
        self.vertices = []
        self.texcoords = []
        self.normals = []
        self.faces = []
        self.load_obj(filepath)
    
    def load_obj(self, filepath):
        """Load OBJ file and parse vertices, normals, texcoords"""
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('v '):
                    # Vertex position
                    parts = line.split()
                    self.vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('vt '):
                    # Texture coordinate
                    parts = line.split()
                    self.texcoords.append([float(parts[1]), float(parts[2])])
                elif line.startswith('vn '):
                    # Normal
                    parts = line.split()
                    self.normals.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('f '):
                    # Face
                    parts = line.split()[1:]
                    face = []
                    for part in parts:
                        indices = part.split('/')
                        # Store vertex/texcoord/normal indices (1-indexed in OBJ)
                        face.append([
                            int(indices[0]) - 1 if indices[0] else 0,
                            int(indices[1]) - 1 if len(indices) > 1 and indices[1] else 0,
                            int(indices[2]) - 1 if len(indices) > 2 and indices[2] else 0
                        ])
                    self.faces.append(face)
    
    def get_vertex_data(self):
        """Convert parsed data to flat array for GPU"""
        vertex_data = []
        
        # Default normal if none exist
        if not self.normals:
            self.normals = [[0, 1, 0]]
        
        # Default texcoord if none exist
        if not self.texcoords:
            self.texcoords = [[0, 0]]
        
        for face in self.faces:
            # Triangulate face (works for quads and triangles)
            for i in range(len(face) - 2):
                for j in [0, i + 1, i + 2]:
                    v_idx, vt_idx, vn_idx = face[j]
                    
                    # Position
                    vertex_data.extend(self.vertices[v_idx])
                    
                    # Normal
                    if vn_idx < len(self.normals):
                        vertex_data.extend(self.normals[vn_idx])
                    else:
                        vertex_data.extend([0, 1, 0])
                    
                    # Texcoord
                    if vt_idx < len(self.texcoords):
                        vertex_data.extend(self.texcoords[vt_idx])
                    else:
                        vertex_data.extend([0, 0])
        
        return np.array(vertex_data, dtype='f4')


class TurbineViewer:
    def __init__(self, obj_path):
        # Initialize Pygame
        pygame.init()
        self.window_size = (1280, 720)
        pygame.display.set_mode(self.window_size, DOUBLEBUF | OPENGL)
        pygame.display.set_caption("Wind Turbine Viewer - ModernGL")
        
        # Create ModernGL context
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.CULL_FACE)
        
        # Load OBJ
        print("Loading OBJ file...")
        obj_loader = OBJLoader(obj_path)
        vertex_data = obj_loader.get_vertex_data()
        print(f"Loaded {len(vertex_data) // 8} vertices")        # Calculate model center and scale
        vertices = np.array(obj_loader.vertices)
        self.model_center = vertices.mean(axis=0)
        self.model_size = vertices.max(axis=0) - vertices.min(axis=0)
        # Make the model much larger - fill more of the screen
        self.model_scale = 10.0 / max(self.model_size)
        print(f"Model center: {self.model_center}, Size: {self.model_size}, Scale: {self.model_scale}")
        
        # Create shader program
        self.prog = self.ctx.program(
            vertex_shader='''
                #version 330
                
                uniform mat4 model;
                uniform mat4 view;
                uniform mat4 projection;
                
                in vec3 in_position;
                in vec3 in_normal;
                in vec2 in_texcoord;
                
                out vec3 v_normal;
                out vec3 v_position;
                out vec2 v_texcoord;
                
                void main() {
                    vec4 world_pos = model * vec4(in_position, 1.0);
                    gl_Position = projection * view * world_pos;
                    v_position = world_pos.xyz;
                    v_normal = mat3(model) * in_normal;
                    v_texcoord = in_texcoord;
                }
            ''',
            fragment_shader='''
                #version 330
                
                uniform vec3 light_pos;
                uniform vec3 camera_pos;
                
                in vec3 v_normal;
                in vec3 v_position;
                in vec2 v_texcoord;
                
                out vec4 f_color;
                
                void main() {
                    // Normalize normal
                    vec3 normal = normalize(v_normal);
                    
                    // Light direction
                    vec3 light_dir = normalize(light_pos - v_position);
                    
                    // Diffuse lighting
                    float diffuse = max(dot(normal, light_dir), 0.0);
                    
                    // View direction
                    vec3 view_dir = normalize(camera_pos - v_position);
                    
                    // Specular lighting
                    vec3 reflect_dir = reflect(-light_dir, normal);
                    float specular = pow(max(dot(view_dir, reflect_dir), 0.0), 32.0);
                    
                    // Ambient
                    float ambient = 0.3;
                    
                    // Base color (light gray)
                    vec3 base_color = vec3(0.8, 0.8, 0.8);
                    
                    // Combine lighting
                    vec3 result = base_color * (ambient + diffuse * 0.6) + vec3(1.0) * specular * 0.3;
                    
                    f_color = vec4(result, 1.0);
                }
            '''
        )
        
        # Create VBO and VAO
        self.vbo = self.ctx.buffer(vertex_data.tobytes())
        self.vao = self.ctx.simple_vertex_array(
            self.prog,
            self.vbo,            'in_position', 'in_normal', 'in_texcoord'        )
        
        # Camera settings - start viewing from slightly below, front-facing
        self.camera_distance = 5.0
        self.camera_rotation_x = -15.0  # Tilt up to look from below
        self.camera_rotation_y = 0.0    # Front-facing
        self.camera_pan_x = 0.0
        self.camera_pan_y = 0.0
        
        # Mouse control
        self.mouse_down = False
        self.last_mouse_pos = (0, 0)
        
        # Clock for FPS
        self.clock = pygame.time.Clock()
        self.running = True
    
    def reset_camera(self):
        """Reset camera to default position"""
        self.camera_distance = 5.0
        self.camera_rotation_x = -15.0  # Tilt up to look from below
        self.camera_rotation_y = 0.0    # Front-facing
        self.camera_pan_x = 0.0
        self.camera_pan_y = 0.0
    
    def handle_events(self):
        """Handle pygame events"""
        for event in pygame.event.get():
            if event.type == QUIT:
                self.running = False
            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1:  # Left mouse button
                    self.mouse_down = True
                    self.last_mouse_pos = event.pos
            elif event.type == MOUSEBUTTONUP:
                if event.button == 1:
                    self.mouse_down = False
            elif event.type == MOUSEMOTION:
                if self.mouse_down:
                    dx = event.pos[0] - self.last_mouse_pos[0]
                    dy = event.pos[1] - self.last_mouse_pos[1]
                    self.camera_rotation_y += dx * 0.5
                    self.camera_rotation_x += dy * 0.5
                    self.camera_rotation_x = max(-89, min(89, self.camera_rotation_x))
                    self.last_mouse_pos = event.pos
            elif event.type == MOUSEWHEEL:
                # Zoom with mouse wheel - allow closer zoom
                self.camera_distance *= (0.9 if event.y > 0 else 1.1)
                self.camera_distance = max(0.1, min(100.0, self.camera_distance))
        
        # Keyboard controls
        keys = pygame.key.get_pressed()
        pan_speed = 0.02
        if keys[K_w]:
            self.camera_pan_y += pan_speed
        if keys[K_s]:
            self.camera_pan_y -= pan_speed
        if keys[K_a]:
            self.camera_pan_x -= pan_speed
        if keys[K_d]:
            self.camera_pan_x += pan_speed
        if keys[K_r]:
            self.reset_camera()
        if keys[K_ESCAPE]:
            self.running = False
    
    def render(self):
        """Render the scene"""
        self.ctx.clear(0.1, 0.1, 0.15)
        
        # Projection matrix
        projection = Matrix44.perspective_projection(
            45.0,  # FOV
            self.window_size[0] / self.window_size[1],  # Aspect ratio
            0.1,  # Near plane
            100.0  # Far plane
        )
        
        # View matrix (camera)
        camera_pos = Vector3([
            self.camera_pan_x,
            self.camera_pan_y,
            self.camera_distance
        ])
        view = Matrix44.look_at(
            camera_pos,
            Vector3([self.camera_pan_x, self.camera_pan_y, 0.0]),
            Vector3([0.0, 1.0, 0.0])
        )
        
        # Apply camera rotation
        view = view * Matrix44.from_x_rotation(np.radians(self.camera_rotation_x))
        view = view * Matrix44.from_y_rotation(np.radians(self.camera_rotation_y))
        
        # Model matrix (center and scale the model)
        model = Matrix44.from_translation(-self.model_center) * Matrix44.from_scale(Vector3([self.model_scale] * 3))
        
        # Set uniforms
        self.prog['model'].write(model.astype('f4').tobytes())
        self.prog['view'].write(view.astype('f4').tobytes())
        self.prog['projection'].write(projection.astype('f4').tobytes())
        self.prog['light_pos'].value = (10.0, 10.0, 10.0)
        self.prog['camera_pos'].value = tuple(camera_pos)
        
        # Render
        self.vao.render()
        
        # Swap buffers
        pygame.display.flip()
    
    def run(self):
        """Main render loop"""
        print("\n=== Controls ===")
        print("Mouse: Left-click and drag to rotate")
        print("Mouse Wheel: Zoom in/out")
        print("W/A/S/D: Pan camera")
        print("R: Reset camera")
        print("ESC: Exit")
        print("================\n")
        
        while self.running:
            self.handle_events()
            self.render()
            self.clock.tick(60)  # 60 FPS
            
            # Display FPS
            fps = self.clock.get_fps()
            pygame.display.set_caption(f"Wind Turbine Viewer - {fps:.0f} FPS")
        
        pygame.quit()


def main():
    # Path to the OBJ file
    obj_path = r"models\38-eolic-obj\EolicOBJ.obj"
    
    if not os.path.exists(obj_path):
        print(f"Error: OBJ file not found at {obj_path}")
        return
    
    viewer = TurbineViewer(obj_path)
    viewer.run()


if __name__ == "__main__":
    main()
