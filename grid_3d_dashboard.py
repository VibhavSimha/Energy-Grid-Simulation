"""
3D Electricity Grid Dashboard - MVP
GPU-accelerated visualization of energy generation and flow
"""

import numpy as np
import moderngl
import pygame
from pygame.locals import *
import pyrr
import time
import pandas as pd

class Grid3DDashboard:
    def __init__(self, width=1200, height=800):
        pygame.init()
        pygame.display.set_mode((width, height), OPENGL | DOUBLEBUF)
        
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        
        # Camera setup
        self.camera_pos = np.array([0.0, 5.0, 10.0])
        self.camera_front = np.array([0.0, -0.3, -1.0])
        self.camera_up = np.array([0.0, 1.0, 0.0])
        
        # Time for animation
        self.time = 0.0
        
        # Initialize 3D models
        self.init_models()
        self.init_shaders()
        
    def init_models(self):
        """Create simple 3D models for energy sources"""
        
        # Wind Turbine (simple cylinder + blades)
        self.wind_turbine_vertices = self.create_cylinder(radius=0.1, height=3.0)
        self.wind_turbine_vbo = self.ctx.buffer(self.wind_turbine_vertices.astype(np.float32).tobytes())
        
        # Solar Panel (flat rectangle)
        self.solar_panel_vertices = self.create_rectangle(width=2.0, height=1.0)
        self.solar_panel_vbo = self.ctx.buffer(self.solar_panel_vertices.astype(np.float32).tobytes())
        
        # Hydro Plant (simple house shape)
        self.hydro_plant_vertices = self.create_house()
        self.hydro_plant_vbo = self.ctx.buffer(self.hydro_plant_vertices.astype(np.float32).tobytes())
        
    def create_cylinder(self, radius=1.0, height=2.0, segments=12):
        """Create a simple cylinder for wind turbine"""
        vertices = []
        for i in range(segments):
            angle1 = 2 * np.pi * i / segments
            angle2 = 2 * np.pi * (i + 1) / segments
            
            # Bottom triangle
            vertices.extend([0, 0, 0])  # center bottom
            vertices.extend([radius * np.cos(angle1), 0, radius * np.sin(angle1)])
            vertices.extend([radius * np.cos(angle2), 0, radius * np.sin(angle2)])
            
            # Top triangle
            vertices.extend([0, height, 0])  # center top
            vertices.extend([radius * np.cos(angle1), height, radius * np.sin(angle1)])
            vertices.extend([radius * np.cos(angle2), height, radius * np.sin(angle2)])
            
            # Side faces (2 triangles per side)
            vertices.extend([radius * np.cos(angle1), 0, radius * np.sin(angle1)])
            vertices.extend([radius * np.cos(angle1), height, radius * np.sin(angle1)])
            vertices.extend([radius * np.cos(angle2), 0, radius * np.sin(angle2)])
            
            vertices.extend([radius * np.cos(angle1), height, radius * np.sin(angle1)])
            vertices.extend([radius * np.cos(angle2), height, radius * np.sin(angle2)])
            vertices.extend([radius * np.cos(angle2), 0, radius * np.sin(angle2)])
        
        return np.array(vertices)
    
    def create_rectangle(self, width=2.0, height=1.0):
        """Create a rectangle for solar panels"""
        vertices = [
            -width/2, 0, -height/2,
             width/2, 0, -height/2,
             width/2, 0,  height/2,
            -width/2, 0, -height/2,
             width/2, 0,  height/2,
            -width/2, 0,  height/2
        ]
        return np.array(vertices)
    
    def create_house(self):
        """Create a simple house shape for hydro plant"""
        vertices = [
            # Base cube
            -1, 0, -1,   1, 0, -1,   1, 2, -1,
            -1, 0, -1,   1, 2, -1,  -1, 2, -1,
             1, 0, -1,   1, 0,  1,   1, 2,  1,
             1, 0, -1,   1, 2,  1,   1, 2, -1,
             1, 0,  1,  -1, 0,  1,  -1, 2,  1,
             1, 0,  1,  -1, 2,  1,   1, 2,  1,
            -1, 0,  1,  -1, 0, -1,  -1, 2, -1,
            -1, 0,  1,  -1, 2, -1,  -1, 2,  1,
        ]
        return np.array(vertices)
    
    def init_shaders(self):
        """Initialize GPU shaders"""
        vertex_shader = '''
        #version 330 core
        
        in vec3 position;
        uniform mat4 mvp_matrix;
        uniform vec3 color;
        out vec3 frag_color;
        
        void main() {
            gl_Position = mvp_matrix * vec4(position, 1.0);
            frag_color = color;
        }
        '''
        
        fragment_shader = '''
        #version 330 core
        
        in vec3 frag_color;
        out vec4 fragColor;
        
        void main() {
            fragColor = vec4(frag_color, 1.0);
        }
        '''
        
        self.program = self.ctx.program(vertex_shader=vertex_shader, fragment_shader=fragment_shader)
        
    def get_mvp_matrix(self, model_matrix):
        """Calculate Model-View-Projection matrix"""
        view = pyrr.matrix44.create_look_at(
            self.camera_pos, 
            self.camera_pos + self.camera_front, 
            self.camera_up
        )
        projection = pyrr.matrix44.create_perspective_projection_matrix(
            45.0, 1200/800, 0.1, 100.0
        )
        return projection @ view @ model_matrix
    
    def load_energy_data(self):
        """Load current energy generation data from your existing model"""
        # This should connect to your optimization.ipynb results
        try:
            df = pd.read_csv('CleanedData.csv')
            latest_row = df.iloc[-1]  # Get latest data point
            
            return {
                'solar': latest_row['generation solar'],
                'wind': latest_row['generation wind onshore'],
                'hydro': latest_row['generation hydro run-of-river and poundage']
            }
        except:
            # Fallback to simulated data
            return {
                'solar': 1000 + 500 * np.sin(self.time * 0.5),
                'wind': 800 + 300 * np.sin(self.time * 0.3),
                'hydro': 600 + 200 * np.sin(self.time * 0.7)
            }
    
    def render_energy_source(self, vbo, position, color, scale=1.0):
        """Render a single energy source"""
        model = pyrr.matrix44.create_from_translation(position)
        model = pyrr.matrix44.multiply(model, pyrr.matrix44.create_scale([scale, scale, scale]))
        mvp = self.get_mvp_matrix(model)
        
        vao = self.ctx.vertex_array(self.program, [(vbo, '3f', 'position')])
        
        self.program['mvp_matrix'].write(mvp.astype(np.float32).tobytes())
        self.program['color'].value = color
        
        vao.render()
    
    def render_energy_flow(self, from_pos, to_pos, intensity):
        """Render energy flow lines between sources"""
        # Simple line rendering - can be enhanced with particle effects
        vertices = np.array([
            from_pos[0], from_pos[1], from_pos[2],
            to_pos[0], to_pos[1], to_pos[2]
        ], dtype=np.float32)
        
        line_vbo = self.ctx.buffer(vertices.tobytes())
        line_vao = self.ctx.vertex_array(self.program, [(line_vbo, '3f', 'position')])
        
        # Color based on intensity
        color = (intensity/1000, 1.0-intensity/1000, 0.5)
        self.program['color'].value = color
        
        model = np.eye(4, dtype=np.float32)
        mvp = self.get_mvp_matrix(model)
        self.program['mvp_matrix'].write(mvp.astype(np.float32).tobytes())
        
        line_vao.render(mode=moderngl.LINES)
    
    def render_frame(self):
        """Render one frame of the visualization"""
        self.ctx.clear()
        
        # Load current energy data
        energy_data = self.load_energy_data()
        
        # Positions for different energy sources
        wind_pos = np.array([-3.0, 0.0, 0.0])
        solar_pos = np.array([0.0, 0.0, 0.0])
        hydro_pos = np.array([3.0, 0.0, 0.0])
        load_center = np.array([0.0, 0.0, -5.0])  # Consumer center
        
        # Render energy sources with size based on generation
        wind_scale = energy_data['wind'] / 1000.0
        solar_scale = energy_data['solar'] / 1000.0
        hydro_scale = energy_data['hydro'] / 1000.0
        
        # Render wind turbine (blue)
        self.render_energy_source(self.wind_turbine_vbo, wind_pos, (0.3, 0.7, 1.0), wind_scale)
        
        # Render solar panel (yellow)
        self.render_energy_source(self.solar_panel_vbo, solar_pos, (1.0, 0.8, 0.2), solar_scale)
        
        # Render hydro plant (green)
        self.render_energy_source(self.hydro_plant_vbo, hydro_pos, (0.2, 0.8, 0.4), hydro_scale)
        
        # Render energy flow lines
        self.render_energy_flow(wind_pos, load_center, energy_data['wind'])
        self.render_energy_flow(solar_pos, load_center, energy_data['solar'])
        self.render_energy_flow(hydro_pos, load_center, energy_data['hydro'])
        
        pygame.display.flip()
    
    def run(self):
        """Main rendering loop"""
        clock = pygame.time.Clock()
        running = True
        
        print("3D Grid Dashboard Started!")
        print("Controls: Mouse to look around, WASD to move")
        
        while running:
            for event in pygame.event.get():
                if event.type == QUIT:
                    running = False
                elif event.type == KEYDOWN:
                    if event.key == K_ESCAPE:
                        running = False
            
            # Handle camera movement
            keys = pygame.key.get_pressed()
            camera_speed = 0.1
            if keys[K_w]:
                self.camera_pos += camera_speed * self.camera_front
            if keys[K_s]:
                self.camera_pos -= camera_speed * self.camera_front
            if keys[K_a]:
                self.camera_pos -= camera_speed * np.cross(self.camera_front, self.camera_up)
            if keys[K_d]:
                self.camera_pos += camera_speed * np.cross(self.camera_front, self.camera_up)
            
            self.time += clock.get_time() / 1000.0
            self.render_frame()
            clock.tick(60)  # 60 FPS
        
        pygame.quit()

if __name__ == "__main__":
    dashboard = Grid3DDashboard()
    dashboard.run()
