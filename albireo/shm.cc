#include "shm.h"


int commShm(int key, int size, int shmflag) {
    key_t _k = key;
    int shmid = shmget(_k, size, shmflag); // 获取消息队列ID
    if(shmid < 0)
    {
        perror("shmget");
        return -2;
    }
    return shmid;

}

int createShareMem(int key, int size){
    return commShm(key, size, IPC_CREAT|CHMOD_ID);
} 

int destroyShareMem(int shmid){
    int _ret = shmctl(shmid, IPC_RMID, 0);
    if(_ret < 0)
    {
        perror("msgctl");
        return -1;
    }
    return 0;
}

int getShareMem(int key, int size){
    return commShm(key, size, IPC_CREAT);
}