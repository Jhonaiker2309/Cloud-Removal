# Despliegue en RunPod

## 1. Crear un Pod

1. Ir a [runpod.io](https://www.runpod.io/) e iniciar sesion
2. Ir a **Pods** > **+ Deploy**
3. Seleccionar GPU (recomendado: **RTX 4090** o **A100** para datasets grandes)
4. Template: **RunPod Pytorch 2.8** (viene con PyTorch 2.8 + CUDA preinstalado)
5. Configurar volumen de disco:
   - **Container Disk**: 20 GB
   - **Volume Disk**: 100+ GB (para el dataset SEN12MS-CR-TS)
6. Click en **Deploy**

## 2. Conectarse al Pod

Desde la interfaz de RunPod, click en **Connect** > **Start Web Terminal** o usar SSH:

```bash
ssh root@<IP_DEL_POD> -p <PUERTO> -i ~/.ssh/id_rsa
```

## 3. Subir el codigo

### Opcion A: Clonar desde GitHub

```bash
cd /workspace
git clone https://github.com/<tu-usuario>/UnCRtainTS.git
cd UnCRtainTS
```

### Opcion B: Subir con rsync/scp

```bash
# Desde tu maquina local
rsync -avz -e "ssh -p <PUERTO>" \
  --exclude='model/results/' \
  --exclude='model/logs/' \
  --exclude='*.pth.tar' \
  --exclude='.git' \
  /home/jhonaiker/Desktop/Clouds/UnCRtainTS/ \
  root@<IP_DEL_POD>:/workspace/UnCRtainTS/
```

### Opcion C: Subir con runpodctl

```bash
# Instalar runpodctl en tu maquina local
# https://github.com/runpod/runpodctl

# Enviar archivos
runpodctl send /home/jhonaiker/Desktop/Clouds/UnCRtainTS

# En el pod, recibir
runpodctl receive <CODIGO>
```

## 4. Instalar dependencias

```bash
cd /workspace/UnCRtainTS
pip install -r requirements.txt
```

> Si el template del pod ya tiene PyTorch 2.8 instalado, torch y torchvision se
> saltaran automaticamente al ya estar satisfechos.

## 5. Descargar el dataset

```bash
cd /workspace/UnCRtainTS/util
chmod +x dl_data.sh
./dl_data.sh
```

El script descarga el dataset SEN12MS-CR-TS interactivamente por regiones.
Asegurate de tener suficiente espacio en el volumen.

Alternativamente, si ya tienes el dataset descargado localmente, subelo al pod:

```bash
# Desde tu maquina local
rsync -avz -e "ssh -p <PUERTO>" \
  /ruta/local/SEN12MS-CR-TS/ \
  root@<IP_DEL_POD>:/workspace/data/SEN12MS-CR-TS/
```

## 6. Entrenar el modelo

```bash
cd /workspace/UnCRtainTS/model

python train_reconstruct.py \
  --experiment_name mi_experimento \
  --root1 /workspace/data/SEN12MSCRtrain \
  --root2 /workspace/data/SEN12MSCRtest \
  --root3 /workspace/data/SEN12MSCR \
  --model uncrtaints \
  --input_t 3 \
  --region all \
  --epochs 20 \
  --lr 0.001 \
  --batch_size 4 \
  --gamma 1.0 \
  --scale_by 10.0 \
  --trained_checkp "" \
  --loss MGNLL \
  --covmode diag \
  --var_nonLinearity softplus \
  --display_step 10 \
  --use_sar \
  --block_type mbconv \
  --n_head 16 \
  --device cuda \
  --res_dir ./results \
  --rdm_seed 1
```

## 7. Inferencia / Testing

```bash
python test_reconstruct.py \
  --experiment_name mi_experimento \
  --root1 /workspace/data/SEN12MSCRtrain \
  --root2 /workspace/data/SEN12MSCRtest \
  --root3 /workspace/data/SEN12MSCR \
  --input_t 3 \
  --region all \
  --export_every 1 \
  --res_dir ./inference \
  --weight_folder ./results
```

## 8. Descargar resultados a tu maquina local

```bash
# Desde tu maquina local
rsync -avz -e "ssh -p <PUERTO>" \
  root@<IP_DEL_POD>:/workspace/UnCRtainTS/model/results/ \
  /home/jhonaiker/Desktop/Clouds/UnCRtainTS/model/results/
```

## 9. Monitorear con TensorBoard

Dentro del pod:

```bash
tensorboard --logdir /workspace/UnCRtainTS/model/logs --port 6006 --bind_all
```

Luego en RunPod: **Connect** > **HTTP Service [6006]** para abrir TensorBoard en el navegador.

## Notas

- **No olvides parar el pod** cuando termines para no incurrir costos innecesarios
- Los archivos en `/workspace` persisten mientras el pod exista (volumen persistente)
- Ajusta `--batch_size` segun la VRAM de la GPU (4 para 24GB, 8+ para 48GB/80GB)
- Para entrenar en background y desconectarte del pod, usa `tmux` o `screen`:
  ```bash
  tmux new -s train
  # ejecutar el comando de entrenamiento
  # Ctrl+B, D para desconectarse
  # tmux attach -t train para reconectarse
  ```
