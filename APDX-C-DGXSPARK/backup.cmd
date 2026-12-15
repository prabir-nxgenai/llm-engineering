####Backing up your work on DGX Spark
####----------------------------------

#  fdisk -l

# lsblk 

# mkfs.ext4 -L usb_data /dev/sda1

# mkdir -p /mnt/usb

# mount /dev/sda1 /mnt/usb

# blkid /dev/sda1

# cat /etc/fstab

# umount /mnt/usb

# mount -a
# chown -R $USER:$USER /mnt/usb
# 755 /mnt/usb

# df -h

####At this point the external USB drive mounted at /mnt/usb is ready to receive backup data.
####Below are the actual backup steps
####-------------------------------------------------------

# mkdir -p /mnt/usb/backup_$(hostname)_$(date +%Y%m%d)

# export BACKUP_DIR=/mnt/usb/backup_$(hostname)_$(date +%Y%m%d)

# systemctl stop docker

# rsync -aAXHv --numeric-ids --progress --exclude='/dev/*' --exclude='/proc/*' --exclude='/sys/*' --exclude='/run/*' --exclude='/tmp/*' --exclude='/mnt/*' --exclude='/media/*' --exclude='/lost+found' --exclude='**/.cache/**' /home /etc /opt /usr/local /var/lib/docker  "$BACKUP_DIR/"

# systemctl start docker

Verify docker is running.

# docker ps

Verify the Backup, check folder structure.


# ls $BACKUP_DIR
docker  etc  home  local  opt


Check backup size

# du -sh "$BACKUP_DIR"
656G	/mnt/usb/backup_spark-6711_20260210


Test Restore (Non-Destructive)

This ensures the backup is usable.

#  rsync -av "$BACKUP_DIR/home/$USER/" /tmp/restore_test/

#  ls /tmp/restore_test

If You Want a Single Compressed Archive

Good for cold storage or transfer.

# tar --xattrs --acls -cpvzf /mnt/usb/dgx_backup_$(date +%Y%m%d).tar.gz /home /etc /opt /usr/local


Restore Example for /home

# rsync -aAXHv /mnt/usb/backup_dgx-spark_20260103/home/ /home/

Restore /opt and /usr/local
These usually contain SDKs, Isaac Lab, DeepStream, etc.

# rsync -aAXHv --numeric-ids --progress \
"$BACKUP_DIR/opt/" /opt/

# rsync -aAXHv --numeric-ids --progress \
"$BACKUP_DIR/usr/local/" /usr/local/


Restore Guide (From Your RSYNC Backup)

Your backup layout looks like this:

$BACKUP_DIR/
├── home/
├── etc/
├── opt/
├── usr/
│   └── local/
└── var/
    └── lib/
        └── docker/


Restore Docker 

Stop Docker.

# systemctl stop docker

OPTIONAL: Clean existing Docker state


# rm -rf /var/lib/docker/*

Restore Docker data

# rsync -aAXHv --numeric-ids --progress \
"$BACKUP_DIR/var/lib/docker/" /var/lib/docker/

Restart Docker

$ sudo systemctl start docker

Verify docker is running.

#  docker ps
#  docker images

Verify Restore

# ls /home/$USER
#  ls /opt
# ls /usr/local





Best Practice Restore Order

Order	Restore
1	/home
2	/opt, /usr/local
3	/etc (selective)
4	/var/lib/docker

Table 3.3: File system restoration order.

 Disaster Recovery Restore

If DGX Spark dies and you reinstalled the OS, follow the steps below to restore your work.

# rsync -aAXHv "$BACKUP_DIR/home/" /home/
# rsync -aAXHv "$BACKUP_DIR/opt/" /opt/
# rsync -aAXHv "$BACKUP_DIR/usr/local/" /usr/local/
# systemctl stop docker
# rsync -aAXHv "$BACKUP_DIR/var/lib/docker/" /var/lib/docker/
# systemctl start docker

This brings back 90% of your work instantly.

