#ifndef _SHM_H_
#define _SHM_H_
#include <string.h>  // strcpy
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <unistd.h>  // read
#include <sys/ipc.h>
#include <sys/msg.h>
#include <sys/shm.h>
#include <sys/sem.h>

#define CHMOD_ID  0777

int createShareMem(int key, int size); 
int destroyShareMem(int shmid);

int getShareMem(int key, int size);

#endif /* _SHM_H*/