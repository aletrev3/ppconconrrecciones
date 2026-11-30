
from skimage.transform import warp_polar
import numpy as np
import jax.numpy as jnp
import torch 
import torch.nn.functional as F
import s2fft 
import jax
from scipy.spatial.transform import Rotation
from rotationshift_3d import RotationShift



from filterbank_diffreq_3d import FourierFilterBank
from selectcoorddiffreq import Coord
from gpu import TORCH_DEVICE, to_gpu, to_cpu  # GPU


class VariantExtraction:


    def warp_spherical_3d_torch(volume_in, center, max_radius, output_shape, device="cpu", thetas=None, phis=None):
        r_dim, theta_dim, phi_dim = output_shape
        z_c, y_c, x_c = (float(v) for v in center)
        D, H, W = volume_in.shape

        m = int(np.ceil(max_radius)) + 2 #2 vxles margin
        z0, z1 = max(int(np.floor(z_c)) - m, 0), min(int(np.floor(z_c)) + m + 1, D)
        y0, y1 = max(int(np.floor(y_c)) - m, 0), min(int(np.floor(y_c)) + m + 1, H)
        x0, x1 = max(int(np.floor(x_c)) - m, 0), min(int(np.floor(x_c)) + m + 1, W)
        sub = volume_in[z0:z1, y0:y1, x0:x1]

        volume = torch.as_tensor(np.ascontiguousarray(sub, dtype=np.float32), device=device) #torch tensor is needed
        z_c, y_c, x_c = z_c - z0, y_c - y0, x_c - x0 #new center in patch coordinates 
        D, H, W = volume.shape 

        r = torch.linspace(0, max_radius, r_dim, device=device)
        theta = torch.as_tensor(thetas, dtype=torch.float32, device=device)
        phi = torch.as_tensor(phis, dtype=torch.float32, device=device) 

        r_grid, theta_grid, phi_grid = torch.meshgrid(r, theta, phi, indexing="ij" ) 

        x = x_c + r_grid * torch.sin(theta_grid) * torch.cos(phi_grid)
        y = y_c + r_grid * torch.sin(theta_grid) * torch.sin(phi_grid)
        z = z_c + r_grid * torch.cos(theta_grid) 

        norm_x = (x / (W - 1)) * 2 - 1
        norm_y = (y / (H - 1)) * 2 - 1
        norm_z = (z / (D - 1)) * 2 - 1

        grid = torch.stack((norm_x, norm_y, norm_z), dim=-1)

        volume_4d = volume.unsqueeze(0).unsqueeze(0).to(device)
        grid_4d = grid.unsqueeze(0)
        patched_volume = F.grid_sample(volume_4d, grid_4d, mode="bilinear", align_corners=True) 

        return patched_volume.squeeze(0).squeeze(0)  

    def spherical_grid(m, max_radius, output_shape, thetas, phis): 
       
        r_dim, theta_dim, phi_dim = output_shape
        r = torch.linspace(0, max_radius, r_dim)
        theta = torch.linspace(0, torch.pi, theta_dim) if thetas is None else torch.as_tensor(thetas, dtype=torch.float32)
        phi = torch.arange(phi_dim) * (2 * torch.pi / phi_dim) if phis is None else torch.as_tensor(phis, dtype=torch.float32)
        rg, tg, pg = torch.meshgrid(r, theta, phi, indexing="ij")
        n = 2 * m + 1
        x = m + rg * torch.sin(tg) * torch.cos(pg)
        y = m + rg * torch.sin(tg) * torch.sin(pg)
        z = m + rg * torch.cos(tg)
        return torch.stack(((x / (n - 1)) * 2 - 1, (y / (n - 1)) * 2 - 1, (z / (n - 1)) * 2 - 1), dim=-1)

    def ExctPatches(filtered_images, pos_coord, patch_rad, polar, output_shape, thetas=None, phis=None, batch=500): #patch extrction from selected coordinates

        coords = [coord for coord in pos_coord if coord.cost != 0]
        patches = []

        if polar: 
           
            n_f = len(filtered_images) #6 subbands
            D, H, W = filtered_images[0].shape 
            m = int(np.ceil(patch_rad)) + 2 
            n = 2 * m + 1
            grid = VariantExtraction.spherical_grid(m, patch_rad, output_shape, thetas, phis).to(TORCH_DEVICE) #GPU
            for i in range(0, len(coords), batch): 
                group = coords[i:i + batch] 
                vox_val = np.zeros((len(group), n_f, n, n, n), dtype=np.float32) 
                for j, c in enumerate(group): 
                    z, y, x = int(c.z), int(c.y), int(c.x)
                    z0, z1 = max(z - m, 0), min(z + m + 1, D)  
                    y0, y1 = max(y - m, 0), min(y + m + 1, H)
                    x0, x1 = max(x - m, 0), min(x + m + 1, W)
                    act_patches = (slice(z0 - (z - m), z1 - (z - m)), slice(y0 - (y - m), y1 - (y - m)), slice(x0 - (x - m), x1 - (x - m))) 
                    for f, image in enumerate(filtered_images):
                        vox_val[(j, f) + act_patches] = image[z0:z1, y0:y1, x0:x1] 
                g = grid.unsqueeze(0).expand(len(group), *grid.shape) 
                out_shp = F.grid_sample(torch.from_numpy(vox_val).to(TORCH_DEVICE), g, mode="bilinear", align_corners=True).cpu().numpy() 
                patches.extend([list(out_shp[j]) for j in range(len(group))]) 
        else:
            for c in coords:
                patch = filtered_images[c.z - patch_rad : c.z + patch_rad + 1, c.y - patch_rad : c.y + patch_rad + 1, c.x - patch_rad : c.x + patch_rad + 1]
                patches.append([patch])

        return (patches)



    _SHT_CACHE = {} #save the calculated matrix

    def matrix_sht(L, n_theta, n_phi):
        val_uni = (L, n_theta, n_phi) 
        if val_uni not in VariantExtraction._SHT_CACHE:
            n = n_theta * n_phi 
            base = np.zeros((n_theta, n_phi))
            columns = []
            for k in range(n):
                base.flat[k] = 1.0
                columns.append(np.asarray(s2fft.forward(base, L, sampling="mw", method="jax", reality=True)).ravel())
                base.flat[k] = 0.0
            VariantExtraction._SHT_CACHE[val_uni] = np.stack(columns, axis=1)   # (L*(2L-1), n)
        return VariantExtraction._SHT_CACHE[val_uni]

    
    def XCorr(sphere_patches, L, batch=500):  #spherical patches corrs
        coord_xcorr = []
  
        P0 = np.asarray(sphere_patches[0][0])
        A = VariantExtraction.matrix_sht(L, P0.shape[1], P0.shape[2])
        patches_now = np.flatnonzero(np.abs(A).sum(axis=1) > 0)
        l_all_vals = patches_now // A.reshape(L, -1, A.shape[1]).shape[1] 
        Ar, Ai = np.ascontiguousarray(A[patches_now].real.T), np.ascontiguousarray(A[patches_now].imag.T) 
        Ar, Ai = to_gpu(Ar), to_gpu(Ai) #GPU 
        B = np.zeros((len(patches_now), L)); B[np.arange(len(patches_now)), l_all_vals] = 1.0
        B = to_gpu(B)


        for i in range(0, len(sphere_patches), batch): 
            P = np.asarray(sphere_patches[i:i + batch], dtype=np.float64) 
            n, n_filters, n_r, n_t, n_p = P.shape
            plane = to_gpu(P.reshape(-1, n_t * n_p)) #GPU
            re = (plane @ Ar).reshape(n, n_filters, n_r, -1) 
            im = (plane @ Ai).reshape(n, n_filters, n_r, -1)

            corrs = {}
            for offset in range(3):
                corrs[offset] = [to_cpu((re[:, f] * re[:, f + offset] + im[:, f] * im[:, f + offset]) @ B)   # (n, radios, L), en GPU; solo vuelve el resultado                    
                                 for f in range(n_filters - 2 * (offset > 0))]
            for j in range(n):
                coord_xcorr.append(tuple([c[j] for c in corrs[o]] for o in range(3))) # los 3 tipos de correlacion

        return coord_xcorr #correlations

    def get_candidates(image_data, mesh_shape, average_aligns_pos, mask, patch_rad, proc_prec, max_candidates=None): #Solo busca las coordenadas de los candidatos
        from detection import ParticleDetection

        template = ParticleDetection.BuildTemplate(average=average_aligns_pos, circular_mask=mask) #template para candidatos con average radial
        corrtm = ParticleDetection.XCorrTM(template = template, micrograph=image_data) #correlacion a lo largo de todo el volumen
        convolveRes = FourierFilterBank.BandpassCorrelation(convolveRes = corrtm, mesh_shape = mesh_shape, particle_size=2 * patch_rad) #se usan los filtros de frecuancia para encontrar particulas bien
        del corrtm
        print(" OK", flush=True)

        xs, ys, zs, costs = ParticleDetection.BuildSearchSpace(convolveRes, patch_rad) #candidate particles according to correlation values
        del convolveRes

        num = min(len(xs), max(1, int(len(xs) * proc_prec / 100))) 
        if max_candidates is not None:
            num = min(num, int(max_candidates))
        selected_xs, selected_ys, selected_zs, selected_costs = xs[:num], ys[:num], zs[:num], costs[:num] 

        candidate_coords = ParticleDetection.candidateCoord(Coord=Coord, selected_xs=selected_xs, selected_ys=selected_ys, selected_zs=selected_zs, selected_costs=selected_costs)
        return candidate_coords, selected_xs, selected_ys, selected_zs

    def radial_average (vol):
                c = (np.array(vol.shape) - 1) / 2 
                zz, yy, xx = np.indices(vol.shape)
                r = np.sqrt((zz - c[0])**2 + (yy - c[1])**2 + (xx - c[2])**2).round().astype(int)
                prof = np.bincount(r.ravel(), vol.ravel()) / np.bincount(r.ravel())
                return prof[r], prof


    """ EIGENVOLUMES    """
        
    
    def AverageRotation3D(average, n_rot=4000, seed=0):
        rots = Rotation.random(n_rot, random_state=seed).as_matrix() 
        return [RotationShift.rotate_volume(average, rot) for rot in rots] #4000 rotations of the average volume, this is in cartesian coordinates, the whole cube is rotated
    

    def ComparisonMatrix(rotational_invariant_images, mask, n_comp=20): 
        im_shape = rotational_invariant_images[0].shape 
        stack = jnp.asarray(rotational_invariant_images, dtype=jnp.float32) 
        images = stack[:, mask]

        images = images - images.mean(axis=1, keepdims=True) 
        images = images / (images.std(axis=1, keepdims=True) + 1e-12) 

        key = jax.random.key(0)
        templates = jax.random.normal(key, (n_comp, images.shape[1])) #20 random vectors to start the eigenimage search
        H = images @ templates.T #project the images onto the random templates to get a good set of templates
        for _ in range(2):
            templates = H.T @ images
            H = images @ templates.T  
        Q, _ = jnp.linalg.qr(templates.T)
        _, S, Vbt = jnp.linalg.svd(images @ Q, full_matrices=False) 
        E = Q @ Vbt.T #back to voxels

        eigenimages = []
        for k in range(n_comp):
            eig = jnp.zeros(im_shape).at[mask].set(E[:, k]) 
            eigenimages.append(eig)
        return eigenimages, S 