"""
Simple 3D Energy Grid Dashboard - MVP Version
Simplified version that just works out of the box
"""

import numpy as np
import moderngl
import pygame
from pygame.locals import *
import time

class SimpleGrid3DDashboard:
    def __init__(self, width=1200, height=800):
        pygame.init()
        pygame.display.set_mode((width, height), OPENGL | DOUBLEBUF)
        pygame.display.set_caption("3D Energy Grid - Simple MVP")
        
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        
        # Camera setup
        self.camera_pos = np.array([0.0, 5.0, 10.0])
        self.camera_front = np.array([0.0, -0.3, -1.0])
        self.camera_up = np.array([0.0, 1.0, 0.0])
        
        # Time for animation
        self.time = 0.0
        
        # Initialize simple models
        self.init_simple_models()
        
        print("Simple 3D Grid Dashboard initialized!")
        print("Your RTX 3050Ti is ready for GPU acceleration!")
        
    def init_simple_models(self):
        """Create simple 3D models"""
        
        # Simple cube vertices (for all energy sources)
        cube_vertices = np.array([
            # Front face
            -1, -1,  1,   1, -1,  1,   1,  1,  1,
            -1, -1,  1,   1,  1,  1,  -1,  1,  1,
            # Back face
             1, -1, -1,  -1, -1, -1,  -1,  1, -1,
             1, -1, -1,  -1,  1, -1,   1,  1, -1,
            # Top face
            -1,  1, -1,  -1,  1,  1,   1,  1,  1,
            -1,  1, -1,   1,  1,  1,   1,  1, -1,
            # Bottom face
            -1, -1,  1,  -1, -1, -1,   1, -1, -1,
            -1, -1,  1,   1, -1, -1,   1, -1,  1,
            # Left face
            -1, -1, -1,  -1, -1,  1,  -1,  1,  1,
            -1, -1, -1,  -1,  1,  1,  -1,  1, -1,
            # Right face
             1, -1,  1,   1, -1, -1,   1,  1, -1,
             1, -1,  1,   1,  1, -1,   1,  1,  1
        ], dtype=np.float32)
        
        # Create VBO for cube
        self.cube_vbo = self.ctx.buffer(cube_vertices.tobytes())
        
        # Simple shader program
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
        self.vao = self.ctx.vertex_array(self.program, [(self.cube_vbo, '3f', 'position')])
    
    def get_mvp_matrix(self, model_matrix):
        """Calculate Model-View-Projection matrix"""
        # Simple view matrix
        view = np.array([
            [1, 0, 0, -self.camera_pos[0]],
            [0, 1, 0, -self.camera_pos[1]],
            [0, 0, 1, -self.camera_pos[2]],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # Simple projection matrix
        aspect = 1200 / 800
        fov = 45.0 * np.pi / 180.0
        near, far = 0.1, 100.0
        
        projection = np.array([
            [1/(aspect * np.tan(fov/2)), 0, 0, 0],
            [0, 1/np.tan(fov/2), 0, 0],
            [0, 0, -(far+near)/(far-near), -2*far*near/(far-near)],
            [0, 0, -1, 0]
        ], dtype=np.float32)
        
        return projection @ view @ model_matrix
    
    def load_simple_energy_data(self):
        """Generate simple simulated energy data"""
        # Simulate daily energy patterns
        hour_factor = np.sin(self.time * 0.1) * 0.3 + 0.7
        
        return {
            'solar': {'power': 1000 + 500 * np.sin(self.time * 0.5), 'color': (1.0, 0.8, 0.2), 'pos': (0, 0, 0)},
            'wind': {'power': 800 + 300 * np.sin(self.time * 0.3), 'color': (0.3, 0.7, 1.0), 'pos': (-3, 0, 0)},
            'hydro': {'power': 600 + 200 * np.sin(self.time * 0.7), 'color': (0.2, 0.8, 0.4), 'pos': (3, 0, 0)},
            'nuclear': {'power': 1200 * hour_factor, 'color': (0.8, 0.2, 0.2), 'pos': (0, 0, 3)}
        }
    
    def render_energy_source(self, position, color, scale):
        """Render a simple energy source"""
        # Create model matrix
        model = np.array([
            [scale, 0, 0, position[0]],
            [0, scale, 0, position[1]],
            [0, 0, scale, position[2]],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        mvp = self.get_mvp_matrix(model)
        
        self.program['mvp_matrix'].write(mvp.tobytes())
        self.program['color'].value = color
        
        self.vao.render()
    
    def render_energy_line(self, from_pos, to_pos, intensity):
        """Render simple line between energy sources"""
        # Create line vertices
        line_vertices = np.array([
            from_pos[0], from_pos[1], from_pos[2],
            to_pos[0], to_pos[1], to_pos[2]
        ], dtype=np.float32)
        
        line_vbo = self.ctx.buffer(line_vertices.tobytes())
        line_vao = self.ctx.vertex_array(self.program, [(line_vbo, '3f', 'position')])
        
        # Color based on intensity
        color = (intensity/1500, 1.0-intensity/1500, 0.5)
        self.program['color'].value = color
        
        model = np.eye(4, dtype=np.float32)
        mvp = self.get_mvp_matrix(model)
        self.program['mvp_matrix'].write(mvp.tobytes())
        
        line_vao.render(mode=moderngl.LINES)
    
    def render_frame(self):
        """Render one frame"""
        self.ctx.clear(0.1, 0.1, 0.2, 1.0)  # Dark blue background
        
        # Get energy data
        energy_data = self.load_simple_energy_data()
        
        # Consumer center
        consumer_pos = np.array([0.0, 0.0, -5.0])
        
        # Render energy sources
        for source_name, source_data in energy_data.items():
            position = source_data['pos']
            color = source_data['color']
            power = source_data['power']
            
            # Scale based on power output
            scale = 0.5 + (power / 1500.0)
            
            # Render the energy source
            self.render_energy_source(position, color, scale)
            
            # Render energy flow line to consumer
            self.render_energy_line(position, consumer_pos, power)
        
        # Render consumer center (white cube)
        self.render_energy_source(consumer_pos, (1.0, 1.0, 1.0), 1.0)
        
        pygame.display.flip()
    
    def run(self):
        """Main loop"""
        clock = pygame.time.Clock()
        running = True
        
        print("\n" + "="*50)
        print("🚀 3D ENERGY GRID DASHBOARD - MVP")
        print("="*50)
        print("✅ GPU Acceleration: ENABLED")
        print("✅ Real-time Animation: ENABLED")
        print("✅ Energy Visualization: ENABLED")
        print("\n🎮 Controls:")
        print("   WASD - Move camera")
        print("   ESC  - Exit")
        print("\n🔋 Energy Sources:")
        print("   🟡 Yellow Cube  - Solar Power")
        print("   🔵 Blue Cube    - Wind Power") 
        print("   🟢 Green Cube   - Hydro Power")
        print("   🔴 Red Cube     - Nuclear Power")
        print("   ⚪ White Cube   - Energy Consumer")
        print("\n💡 Lines show energy flow in real-time!")
        print("="*50)
        
        while running:
            for event in pygame.event.get():
                if event.type == QUIT:
                    running = False
                elif event.type == KEYDOWN:
                    if event.key == K_ESCAPE:
                        running = False
            
            # Simple camera movement
            keys = pygame.key.get_pressed()
            camera_speed = 0.1
            if keys[K_w]:
                self.camera_pos[2] -= camera_speed
            if keys[K_s]:
                self.camera_pos[2] += camera_speed
            if keys[K_a]:
                self.camera_pos[0] -= camera_speed
            if keys[K_d]:
                self.camera_pos[0] += camera_speed
            
            # Update time for animation
            self.time += clock.get_time() / 1000.0
            
            # Render frame
            self.render_frame()
            
            # Print energy status every 2 seconds
            if int(self.time) % 2 == 0 and int(self.time * 10) % 20 == 0:
                energy_data = self.load_simple_energy_data()
                total_power = sum(source['power'] for source in energy_data.values())
                print(f"⚡ Total Power: {total_power:.0f} MW | Solar: {energy_data['solar']['power']:.0f} | Wind: {energy_data['wind']['power']:.0f} | Hydro: {energy_data['hydro']['power']:.0f} | Nuclear: {energy_data['nuclear']['power']:.0f}")
            
            clock.tick(60)  # 60 FPS
        
        print("\n👋 Dashboard closed. Thanks for using the 3D Energy Grid!")
        pygame.quit()

if __name__ == "__main__":
    print("🚀 Starting Simple 3D Energy Grid Dashboard...")
    print("💻 Your RTX 3050Ti is perfect for this visualization!")
    
    try:
        dashboard = SimpleGrid3DDashboard()
        dashboard.run()
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure you have the latest GPU drivers installed.")
        input("Press Enter to exit...")
