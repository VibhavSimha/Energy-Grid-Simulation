"""
Enhanced 3D Electricity Grid Dashboard
Real-time GPU-accelerated visualization with live data integration
"""

import numpy as np
import moderngl
import pygame
from pygame.locals import *
import pyrr
import time
import math
from energy_data_bridge import EnergyDataBridge

class EnhancedGrid3DDashboard:
    def __init__(self, width=1400, height=900):
        pygame.init()
        self.screen = pygame.display.set_mode((width, height), OPENGL | DOUBLEBUF)
        pygame.display.set_caption("3D Energy Grid Dashboard - Real Time")
        
        self.ctx = moderngl.create_context()
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        
        # Camera setup
        self.camera_pos = np.array([0.0, 8.0, 15.0])
        self.camera_front = np.array([0.0, -0.4, -1.0])
        self.camera_up = np.array([0.0, 1.0, 0.0])
        self.camera_yaw = -90.0
        self.camera_pitch = -20.0
        
        # Animation and data
        self.time = 0.0
        self.particle_time = 0.0
        self.data_bridge = EnergyDataBridge()
        self.current_energy_data = None
        
        # Initialize components
        self.init_shaders()
        self.init_models()
        self.init_particles()
        
        # UI Font
        pygame.font.init()
        self.font = pygame.font.Font(None, 36)
        
        print("Enhanced 3D Grid Dashboard initialized!")
        
    def init_shaders(self):
        """Initialize GPU shaders for different rendering needs"""
        
        # Basic model shader
        model_vertex = '''
        #version 330 core
        
        in vec3 position;
        in vec3 normal;
        uniform mat4 mvp_matrix;
        uniform mat4 model_matrix;
        uniform vec3 color;
        uniform float intensity;
        
        out vec3 frag_color;
        out vec3 frag_normal;
        out float frag_intensity;
        
        void main() {
            gl_Position = mvp_matrix * vec4(position, 1.0);
            frag_color = color;
            frag_normal = (model_matrix * vec4(normal, 0.0)).xyz;
            frag_intensity = intensity;
        }
        '''
        
        model_fragment = '''
        #version 330 core
        
        in vec3 frag_color;
        in vec3 frag_normal;
        in float frag_intensity;
        out vec4 fragColor;
        
        void main() {
            vec3 light_dir = normalize(vec3(1.0, 1.0, 1.0));
            float diff = max(dot(normalize(frag_normal), light_dir), 0.2);
            
            vec3 final_color = frag_color * diff * (0.5 + frag_intensity * 0.5);
            fragColor = vec4(final_color, 0.9);
        }
        '''
        
        self.model_program = self.ctx.program(vertex_shader=model_vertex, fragment_shader=model_fragment)
        
        # Particle shader for energy flow
        particle_vertex = '''
        #version 330 core
        
        in vec3 position;
        uniform mat4 mvp_matrix;
        uniform vec3 color;
        uniform float time;
        uniform float flow_speed;
        
        out vec3 frag_color;
        out float alpha;
        
        void main() {
            vec3 animated_pos = position;
            
            // Animate particle along path
            float t = fract(time * flow_speed);
            animated_pos.y += sin(t * 3.14159) * 0.5;
            
            gl_Position = mvp_matrix * vec4(animated_pos, 1.0);
            gl_PointSize = 8.0;
            
            frag_color = color;
            alpha = sin(t * 3.14159);
        }
        '''
        
        particle_fragment = '''
        #version 330 core
        
        in vec3 frag_color;
        in float alpha;
        out vec4 fragColor;
        
        void main() {
            vec2 coord = gl_PointCoord - vec2(0.5);
            float dist = length(coord);
            if(dist > 0.5) discard;
            
            float intensity = 1.0 - dist * 2.0;
            fragColor = vec4(frag_color, alpha * intensity);
        }
        '''
        
        self.particle_program = self.ctx.program(vertex_shader=particle_vertex, fragment_shader=particle_fragment)
        
    def init_models(self):
        """Create 3D models for energy sources"""
        
        # Wind Turbine
        self.wind_vertices, self.wind_normals = self.create_detailed_cylinder(0.15, 4.0)
        self.wind_vbo = self.ctx.buffer(np.column_stack([self.wind_vertices, self.wind_normals]).astype(np.float32).tobytes())
        self.wind_vao = self.ctx.vertex_array(self.model_program, [(self.wind_vbo, '3f 3f', 'position', 'normal')])
        
        # Solar Panel Array
        self.solar_vertices, self.solar_normals = self.create_solar_array(3.0, 2.0)
        self.solar_vbo = self.ctx.buffer(np.column_stack([self.solar_vertices, self.solar_normals]).astype(np.float32).tobytes())
        self.solar_vao = self.ctx.vertex_array(self.model_program, [(self.solar_vbo, '3f 3f', 'position', 'normal')])
        
        # Hydro Plant
        self.hydro_vertices, self.hydro_normals = self.create_hydro_plant()
        self.hydro_vbo = self.ctx.buffer(np.column_stack([self.hydro_vertices, self.hydro_normals]).astype(np.float32).tobytes())
        self.hydro_vao = self.ctx.vertex_array(self.model_program, [(self.hydro_vbo, '3f 3f', 'position', 'normal')])
        
        # Nuclear Plant
        self.nuclear_vertices, self.nuclear_normals = self.create_nuclear_plant()
        self.nuclear_vbo = self.ctx.buffer(np.column_stack([self.nuclear_vertices, self.nuclear_normals]).astype(np.float32).tobytes())
        self.nuclear_vao = self.ctx.vertex_array(self.model_program, [(self.nuclear_vbo, '3f 3f', 'position', 'nuclear')])
        
        # Central Load Hub
        self.hub_vertices, self.hub_normals = self.create_load_hub()
        self.hub_vbo = self.ctx.buffer(np.column_stack([self.hub_vertices, self.hub_normals]).astype(np.float32).tobytes())
        self.hub_vao = self.ctx.vertex_array(self.model_program, [(self.hub_vbo, '3f 3f', 'position', 'normal')])
        
    def create_detailed_cylinder(self, radius, height, segments=16):
        """Create a detailed cylinder with normals"""
        vertices = []
        normals = []
        
        for i in range(segments):
            angle1 = 2 * np.pi * i / segments
            angle2 = 2 * np.pi * (i + 1) / segments
            
            cos1, sin1 = np.cos(angle1), np.sin(angle1)
            cos2, sin2 = np.cos(angle2), np.sin(angle2)
            
            # Side faces
            vertices.extend([
                radius * cos1, 0, radius * sin1,
                radius * cos1, height, radius * sin1,
                radius * cos2, 0, radius * sin2,
                radius * cos1, height, radius * sin1,
                radius * cos2, height, radius * sin2,
                radius * cos2, 0, radius * sin2
            ])
            
            normals.extend([
                cos1, 0, sin1,  cos1, 0, sin1,  cos2, 0, sin2,
                cos1, 0, sin1,  cos2, 0, sin2,  cos2, 0, sin2
            ])
        
        return np.array(vertices), np.array(normals)
    
    def create_solar_array(self, width, height, panels=4):
        """Create a solar panel array"""
        vertices = []
        normals = []
        
        panel_width = width / panels
        for i in range(panels):
            x_offset = (i - panels/2 + 0.5) * panel_width
            
            # Panel rectangle (slightly angled)
            vertices.extend([
                x_offset - panel_width/2, 0.2, -height/2,
                x_offset + panel_width/2, 0.2, -height/2,
                x_offset + panel_width/2, 0.2, height/2,
                x_offset - panel_width/2, 0.2, -height/2,
                x_offset + panel_width/2, 0.2, height/2,
                x_offset - panel_width/2, 0.2, height/2
            ])
            
            normals.extend([0, 1, 0] * 6)
        
        return np.array(vertices), np.array(normals)
    
    def create_hydro_plant(self):
        """Create a hydro plant with dam structure"""
        vertices = []
        normals = []
        
        # Dam wall
        width, height, depth = 3.0, 2.5, 0.5
        
        faces = [
            # Front face
            ([-width/2, 0, depth/2], [width/2, 0, depth/2], [width/2, height, depth/2], [-width/2, height, depth/2], [0, 0, 1]),
            # Back face  
            ([width/2, 0, -depth/2], [-width/2, 0, -depth/2], [-width/2, height, -depth/2], [width/2, height, -depth/2], [0, 0, -1]),
            # Top face
            ([-width/2, height, -depth/2], [-width/2, height, depth/2], [width/2, height, depth/2], [width/2, height, -depth/2], [0, 1, 0])
        ]
        
        for face in faces:
            p1, p2, p3, p4, normal = face
            vertices.extend([*p1, *p2, *p3, *p1, *p3, *p4])
            normals.extend([*normal] * 6)
        
        return np.array(vertices), np.array(normals)
    
    def create_nuclear_plant(self):
        """Create a nuclear plant with cooling towers"""
        vertices = []
        normals = []
        
        # Cooling tower (simplified cone)
        radius_bottom, radius_top, height = 1.0, 0.6, 3.0
        segments = 12
        
        for i in range(segments):
            angle1 = 2 * np.pi * i / segments
            angle2 = 2 * np.pi * (i + 1) / segments
            
            # Bottom ring
            x1, z1 = radius_bottom * np.cos(angle1), radius_bottom * np.sin(angle1)
            x2, z2 = radius_bottom * np.cos(angle2), radius_bottom * np.sin(angle2)
            
            # Top ring
            x3, z3 = radius_top * np.cos(angle1), radius_top * np.sin(angle1)
            x4, z4 = radius_top * np.cos(angle2), radius_top * np.sin(angle2)
            
            vertices.extend([
                x1, 0, z1,  x2, 0, z2,  x3, height, z3,
                x2, 0, z2,  x4, height, z4,  x3, height, z3
            ])
            
            # Simple normal calculation
            normals.extend([[1, 0, 0]] * 6)
        
        return np.array(vertices), np.array(normals)
    
    def create_load_hub(self):
        """Create a central load distribution hub"""
        vertices = []
        normals = []
        
        # Simple octagonal base
        segments = 8
        radius, height = 1.5, 1.0
        
        for i in range(segments):
            angle1 = 2 * np.pi * i / segments
            angle2 = 2 * np.pi * (i + 1) / segments
            
            x1, z1 = radius * np.cos(angle1), radius * np.sin(angle1)
            x2, z2 = radius * np.cos(angle2), radius * np.sin(angle2)
            
            # Side face
            vertices.extend([
                x1, 0, z1,  x2, 0, z2,  x2, height, z2,
                x1, 0, z1,  x2, height, z2,  x1, height, z1
            ])
            
            normals.extend([[np.cos(angle1), 0, np.sin(angle1)]] * 6)
        
        return np.array(vertices), np.array(normals)
    
    def init_particles(self):
        """Initialize particle system for energy flow"""
        self.particles_per_line = 20
        self.flow_lines = []
        
    def create_energy_flow_particles(self, start_pos, end_pos, intensity):
        """Create animated particles between two points"""
        particles = []
        
        for i in range(self.particles_per_line):
            t = i / self.particles_per_line
            # Add some curve to the path
            curve_height = 2.0 * np.sin(np.pi * t)
            
            particle_pos = (
                start_pos[0] * (1-t) + end_pos[0] * t,
                start_pos[1] * (1-t) + end_pos[1] * t + curve_height,
                start_pos[2] * (1-t) + end_pos[2] * t
            )
            particles.append(particle_pos)
        
        return np.array(particles, dtype=np.float32)
    
    def get_mvp_matrix(self, model_matrix):
        """Calculate Model-View-Projection matrix"""
        view = pyrr.matrix44.create_look_at(
            self.camera_pos, 
            self.camera_pos + self.camera_front, 
            self.camera_up
        )
        projection = pyrr.matrix44.create_perspective_projection_matrix(
            45.0, 1400/900, 0.1, 100.0
        )
        return projection @ view @ model_matrix
    
    def render_energy_source(self, vao, position, color, scale, intensity):
        """Render an energy source with intensity-based effects"""
        model = pyrr.matrix44.create_from_translation(position)
        model = pyrr.matrix44.multiply(model, pyrr.matrix44.create_scale([scale, scale, scale]))
        mvp = self.get_mvp_matrix(model)
        
        self.model_program['mvp_matrix'].write(mvp.astype(np.float32).tobytes())
        self.model_program['model_matrix'].write(model.astype(np.float32).tobytes())
        self.model_program['color'].value = color
        self.model_program['intensity'].value = intensity
        
        vao.render()
    
    def render_energy_flows(self):
        """Render animated energy flow particles"""
        if not self.current_energy_data:
            return
            
        hub_pos = np.array([0.0, 1.0, -6.0])
        
        for source_name, source_data in self.current_energy_data['sources'].items():
            if source_data['generation'] < 100:  # Skip very low generation
                continue
                
            source_pos = np.array(source_data['position'])
            source_pos[1] = 2.0  # Lift to connection height
            
            # Create particle path
            particles = self.create_energy_flow_particles(source_pos, hub_pos, source_data['generation'])
            
            if len(particles) > 0:
                particle_vbo = self.ctx.buffer(particles.tobytes())
                particle_vao = self.ctx.vertex_array(self.particle_program, [(particle_vbo, '3f', 'position')])
                
                model = np.eye(4, dtype=np.float32)
                mvp = self.get_mvp_matrix(model)
                
                self.particle_program['mvp_matrix'].write(mvp.astype(np.float32).tobytes())
                self.particle_program['color'].value = source_data['color']
                self.particle_program['time'].value = self.particle_time
                self.particle_program['flow_speed'].value = min(source_data['generation'] / 1000.0, 2.0)
                
                particle_vao.render(mode=moderngl.POINTS)
    
    def render_ui_overlay(self):
        """Render UI information overlay"""
        if not self.current_energy_data:
            return
            
        # Convert OpenGL to pygame surface for UI
        self.ctx.finish()
        
        # Create semi-transparent overlay
        overlay = pygame.Surface((400, 300))
        overlay.set_alpha(200)
        overlay.fill((20, 20, 40))
        
        y_offset = 10
        title_text = self.font.render("Energy Generation Status", True, (255, 255, 255))
        overlay.blit(title_text, (10, y_offset))
        y_offset += 40
        
        total_load = self.current_energy_data.get('total_load', 0)
        load_text = self.font.render(f"Total Load: {total_load:.0f} MW", True, (255, 255, 100))
        overlay.blit(load_text, (10, y_offset))
        y_offset += 30
        
        for source_name, source_data in self.current_energy_data['sources'].items():
            if source_data['generation'] > 50:  # Only show significant sources
                short_name = source_name.replace('generation ', '').title()
                color = tuple(int(c * 255) for c in source_data['color'])
                
                source_text = self.font.render(
                    f"{short_name}: {source_data['generation']:.0f} MW ({source_data['percentage']:.1f}%)", 
                    True, color
                )
                overlay.blit(source_text, (10, y_offset))
                y_offset += 25
        
        # Blit overlay to screen (this requires pygame integration)
        # For now, just print to console
        
    def handle_mouse_look(self, rel):
        """Handle mouse look for camera control"""
        sensitivity = 0.1
        self.camera_yaw += rel[0] * sensitivity
        self.camera_pitch -= rel[1] * sensitivity
        
        self.camera_pitch = max(-89.0, min(89.0, self.camera_pitch))
        
        front = np.array([
            np.cos(np.radians(self.camera_yaw)) * np.cos(np.radians(self.camera_pitch)),
            np.sin(np.radians(self.camera_pitch)),
            np.sin(np.radians(self.camera_yaw)) * np.cos(np.radians(self.camera_pitch))
        ])
        self.camera_front = front / np.linalg.norm(front)
    
    def render_frame(self):
        """Render one complete frame"""
        self.ctx.clear(0.05, 0.05, 0.15, 1.0)  # Dark blue background
        
        # Update energy data
        new_data = self.data_bridge.get_latest_data()
        if new_data:
            self.current_energy_data = new_data
        elif not self.current_energy_data:
            self.current_energy_data = self.data_bridge.get_real_time_data()
        
        if self.current_energy_data:
            # Render energy sources
            for source_name, source_data in self.current_energy_data['sources'].items():
                position = source_data['position']
                color = source_data['color']
                generation = source_data['generation']
                intensity = min(generation / 2000.0, 2.0)  # Normalize intensity
                scale = 0.8 + intensity * 0.4
                
                if 'wind' in source_name:
                    self.render_energy_source(self.wind_vao, position, color, scale, intensity)
                elif 'solar' in source_name:
                    self.render_energy_source(self.solar_vao, position, color, scale, intensity)
                elif 'hydro' in source_name:
                    self.render_energy_source(self.hydro_vao, position, color, scale, intensity)
                elif 'nuclear' in source_name:
                    self.render_energy_source(self.nuclear_vao, position, color, scale, intensity)
            
            # Render central hub
            hub_pos = np.array([0.0, 0.0, -6.0])
            self.render_energy_source(self.hub_vao, hub_pos, (0.8, 0.8, 0.9), 1.0, 1.0)
            
            # Render energy flows
            self.render_energy_flows()
        
        pygame.display.flip()
    
    def run(self):
        """Main rendering loop"""
        clock = pygame.time.Clock()
        running = True
        mouse_locked = False
        
        # Start data stream
        self.data_bridge.start_data_stream(update_interval=0.5)
        
        print("Enhanced 3D Grid Dashboard Started!")
        print("Controls:")
        print("  WASD - Move camera")
        print("  Mouse - Look around (click to lock/unlock)")
        print("  ESC - Exit")
        
        while running:
            for event in pygame.event.get():
                if event.type == QUIT:
                    running = False
                elif event.type == KEYDOWN:
                    if event.key == K_ESCAPE:
                        running = False
                    elif event.key == K_SPACE:
                        mouse_locked = not mouse_locked
                        pygame.mouse.set_visible(not mouse_locked)
                elif event.type == MOUSEMOTION and mouse_locked:
                    self.handle_mouse_look(event.rel)
                elif event.type == MOUSEBUTTONDOWN:
                    mouse_locked = not mouse_locked
                    pygame.mouse.set_visible(not mouse_locked)
            
            # Handle camera movement
            keys = pygame.key.get_pressed()
            camera_speed = 0.2
            if keys[K_w]:
                self.camera_pos += camera_speed * self.camera_front
            if keys[K_s]:
                self.camera_pos -= camera_speed * self.camera_front
            if keys[K_a]:
                self.camera_pos -= camera_speed * pyrr.vector3.normalise(np.cross(self.camera_front, self.camera_up))
            if keys[K_d]:
                self.camera_pos += camera_speed * pyrr.vector3.normalise(np.cross(self.camera_front, self.camera_up))
            if keys[K_q]:
                self.camera_pos[1] += camera_speed
            if keys[K_e]:
                self.camera_pos[1] -= camera_speed
            
            # Update time
            dt = clock.get_time() / 1000.0
            self.time += dt
            self.particle_time += dt * 2.0  # Faster particle animation
            
            # Render frame
            self.render_frame()
            
            # Display energy data in console (every 2 seconds)
            if int(self.time) % 2 == 0 and int(self.time * 10) % 20 == 0:
                if self.current_energy_data:
                    print(f"\nTime: {self.current_energy_data.get('timestamp', 'Unknown')}")
                    print(f"Total Load: {self.current_energy_data.get('total_load', 0):.0f} MW")
                    for source, data in self.current_energy_data['sources'].items():
                        if data['generation'] > 100:
                            print(f"  {source.replace('generation ', '')}: {data['generation']:.0f} MW ({data['percentage']:.1f}%)")
            
            clock.tick(60)  # 60 FPS
        
        # Cleanup
        self.data_bridge.stop_data_stream()
        pygame.quit()

if __name__ == "__main__":
    dashboard = EnhancedGrid3DDashboard()
    dashboard.run()
